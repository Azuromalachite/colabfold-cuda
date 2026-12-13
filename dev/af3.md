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

## AlphaFold 3's pair attention counted in passes over memory (2026-12-12)

ESMFold2's pair kernels turned out to sit on their bytes through HBM at the card's bandwidth (dev/ef2.md: 3.3 TB/s by a copy
kernel, `t/bw.cu`; a 512-token bf16 pair at 128 channels is 67 MB, 0.02 ms a pass). The same count for one triangle
attention at 512 tokens (424 a fold), against each kernel's measured time:

| kernel | reads | writes | at 3.3 TB/s | measured | share |
|---|---|---|---|---|---|
| `gin90K` | the pair 67 MB | q, k, v 151 MB (the gate's quarter is gout90's) | 0.066 ms | 0.113 ms | 58% |
| `flash90K` | q, k, v 151-201 MB (the bias is L2's) | the gathered output 67 MB | ~0.08 ms | 0.32 ms | 25% |
| `goutg90K` | the gathered 67 MB, the pair 67 MB | the pair 67 MB | 0.06 ms | 0.066 ms | 90% |

So the projection and the output kernels ARE memory passes, and the attention is a quarter one. What that says about the
ideas already tried: holding K and V resident in `flash90` moved no bytes off HBM (they were still read from it) and won
nothing; a fourth ring stage could not help. And what is left, in bytes:
- **q | k | v never written**: a block that owns (row, head) LayerNorms the pair row and projects its own keys and values in
  shared memory. It removes qkvg's write and read (~350 MB) and adds three more reads of the pair row (one a head, 201 MB):
  net ~150-200 MB an attention, ~0.05 ms, ~20-25 ms of a 700 ms fold at 512 tokens, to ~768 tokens (a head's K and V are 128 B
  a key). My earlier "4%, not 10%" was the right size for the wrong reason (I counted shared-memory traffic).
- **q and k e4m3, v f16** (the emulation: q, k, v through e4m3 are 0.01-0.02 A; P is not free, so V stays): a third of
  qkvg's bytes, written and read - ~130 MB an attention, ~15 ms a fold. Checked for whoever builds it:
  `wgmma ... m64n64k32.f16.e4m3.e4m3` assembles and runs (flash90's f16 scores seeded from the bias can stay as they are);
  K goes in as a 2 KB tile of 32-byte rows under the 32B swizzle (the 16-wide form's `desc32`); the two scales must
  multiply to one because the bias seeds the accumulators unscaled - K x4 and Q x1/4 keep both in e4m3's normal range
  (x16 on K was used in the emulation without clipping); q can stay f16 in memory and be converted in the registers where
  its bias and scale are already applied, which is half the saving (~6 ms) for a third of the work.
Neither built yet.

**Built: the keys e4m3 between `gin90K` and `flash90K`** (`K8`, an FP8 form under `fl90::GATE_OUT`; `AF3_K8=0` for f16).
gin90 writes the keys' block e4m3 at x4 - bytes at the head of its quarter, half that block's bytes - and flash90 takes a
2 KB key tile and one `m64n64k32.f16.e4m3.e4m3` product a tile for its scores, Q converted to e4m3 x1/4 in the registers where
its bias and scale are applied (q itself still f16 in memory). Trunk 406.3 -> 401.1 ms at 512 tokens, 2,073.5 -> 2,016.8 at
1,024, level at 256 - the byte count's prediction (~6 ms at 512). 5CAJ with its alignment, three seeds, same seed against
the f16 keys: 0.02 / 0.02 / 0.04 A, pLDDT 95.26 for 95.23. The gate: `af3-kitchen-sink` reads pLDDT 85.02 for 83.62 (the
case the 2026-11-15 notes found chaotic under any rounding, 64 to 83) and `af3-glycan` 45.93 for 44.88 (seed noise, above):
the baseline is re-recorded for those two; AlphaFold 2, which takes the same kernels, passes unmoved. The queries' block
e4m3 in memory as well (decoded by hand in flash90 where q's bias and scale are applied) was built next and is NOT a win:
0.01-0.03 A, but the trunk 98.3 -> 99.5 ms at 256 tokens, 401.1 -> 404.3 at 512, 2,016.8 -> 2,026.4 at 1,024 - a query tile is read
once an item, where a key tile is read once a query tile, so its bytes were never the cost and its decode is. Reverted.

**Built, opt-in (`AF3_COND8=1`): the diffusion's two per-step conditioning products as FP8 GEMMs.** Each step projects the
tokens' conditioning into every block's adaptive-LayerNorm scale, shift and gates: 392 -> 73,728 and 36,864 columns, the two
largest GEMMs of a step (33 + 17 us at 256 tokens, 55 + 29 at 512). As e4m3 (one kernel converts both inputs, their rows
padded to 416 - cuBLASLt has no FP8 algorithm for a K of 392 - and the weights e4m3): 24 + 12 us and 39 + 22. The diffusion
175.6 -> 173.5 ms at 128 tokens, 201.7 -> 199.3 at 256, 263.1 -> 259.0 at 512, 418.5 -> 411.0 at 1,024. AlphaFold 3 on 5CAJ, three
seeds: 0.03-0.04 A from the fold beside it, pLDDT within 0.05. 🔴 The operands' scale has to come from their range: at a
fixed x4 Boltz-2's conditioning clipped and its 6mrr lost 3.7 pLDDT (0.58 -> 0.72 A); with the scale taken from the first
eager step's maximum that case passes. But the family's gate cases still move - boltz2-5caj-template 0.285 -> 0.370 A at an
unmoved pLDDT 97.7, intellifold2 / openbind0 / helico 6mrr-type cases 0.05-0.12 A either way - and a per-step GEMM this wide
is not worth five re-recorded cases. Off by default; the host-side switch costs the kernels nothing.

**`flash90K` as two rows x two query tiles a block (2026-12-12, `QQ`): exact, trunk 0.7-1.5%.** At 1,024 tokens the attention
is 37% of all kernel time (911 ms, 1.07 ms a call), and its stream into shared memory counted out is its whole time: 16,384
items x 16 key tiles x 32 KB a stage = 8.4 GB a call, 7.8 TB/s against the ~8 a block can fill at (`t/fill.cu`). A stage was
one bias tile shared by four rows (8 KB) and four rows' keys and values (4 x 6 KB with the keys e4m3). Two rows x two query
tiles is two bias tiles and two rows' keys and values: 28 KB, an eighth less, the same arithmetic on the same tiles.
Byte-identical folds (5CAJ at 261 tokens, an odd tile count); trunk 212.6 -> 210.4 ms at 384 tokens, 389.1 -> 386.4 at 512,
1,971 -> 1,941 at 1,024, level at 256. A quarter of what the byte count promised at 1,024 (30 of ~110 ms), so the fill rate
is a ceiling there, not the whole story. `AF3_FL_QQ=0` for four rows. What the count says would pay much more and is an
approximation: V e4m3 (a third of a stage's bytes), which needs P e4m3 - 0.14 A / -0.28 pLDDT on 5CAJ, emulated - and a
transposed copy of each V tile in shared memory, since wgmma has no transposed B for 8-bit operands.

**The queries e4m3 after all - written already scaled (`Q8`, 2026-12-12).** The first attempt stored q e4m3 at x16 and decoded
it by hand in `flash90K`, and lost. The pair attention's queries carry no bias, so `gin90K` can write them as the very bytes
the score product wants - e4m3 of q x (scale log2 e / 4) - and `flash90K` loads a 2 KB tile a row and reads its Q fragments
out of it with four 4-byte loads: no decode, no conversion, half the bytes written and read. Trunk 96.4 -> 96.0 ms at 256
tokens, 387.0 -> 384.4 at 512, 1,936 -> 1,933 at 1,024. 5CAJ, three seeds, same seed against f16 queries: 0.02 / 0.03 / 0.02 A,
pLDDT within 0.07. The caller arms it with the score scale (`fl90::GATE_OUT.qs`) and flash90 refuses a query bias or
another scale; `AF3_Q8=0` leaves the queries f16. The gate: `af3-kitchen-sink` 85.02 -> 84.30 (chaotic) and
`helico-5caj-contacts` 1.354 -> 1.420 A at pLDDT 90.86 -> 90.63 - the Helico case has moved 0.05-0.07 A under every rounding
change tried on it; the baseline is re-recorded for those two. AlphaFold 2 (which does not arm it) passes unmoved.

**`QQ` for the other flash90 forms** (Protenix-2's gated 32-wide attention, four warpgroups as two rows x two query tiles;
Chai-1's 64-wide, two warpgroups as one row x two query tiles): a stage 32 KB where it was 40. Byte-identical folds (5CAJ,
both models); trunk 838.7 -> 836.8 ms (Protenix-2) and 607.3 -> 604.7 (Chai-1) at 512 tokens, level at 256. Small - these
models' attention is fed by f16 keys and gated in the kernel - but exact.

## `flash90K` with its bias RESIDENT (2026-12-12, `RB`): exact, trunk 4-5% at 384-512 tokens

After the keys and queries went e4m3 and the blocks to two rows x two query tiles, 16 of a stage's 28 KB were the two bias
tiles - and the bias of a (head, query-tile pair) is the same for every row group. So a block now keeps to ONE such pair:
block c takes pair c % NC (NC = heads x pairs: 16 at 512 tokens) and every J-th row group from c / NC, loads the pair's
2 x tiles bias tiles once (128 KB at 512 tokens) and then streams keys and values alone, 12 KB a stage. The room comes from
a tighter layout (stages of keys and values only, 2 KB query slots): 211 KB in all.
Byte-identical folds (5CAJ at 261 tokens, an odd tile count). Warm trunk: 41.5 -> 41.1 ms at 128 tokens, 96.8 -> 95.9 at 256,
212.2 -> 200.8 at 384, 391.3 -> 375.9 at 512. To 512 tokens (eight key tiles: the two query tiles' bias is 128 KB); above that
the streamed form runs as before. One query tile's bias at 1,024 tokens is 128 KB too, and that form was built as well
(four rows, a ring of two stages, the shared memory within 512 bytes of the limit): the same folds, and the trunk 969.8 ->
1,067.5 ms at 768 tokens, 1,968.4 -> 1,968.6 at 1,024 - the ring of two costs what the bias saves. Not kept. (Nor is it the ring: the same
with the rows packed 6 KB each so that a ring of THREE fits, to 896 tokens - 630.2 -> 628.1 ms at 640 tokens, 965.9 -> 1,028.2
at 768, 1,424.7 -> 1,447.6 at 896. With four rows a block the bias is a quarter of a stage, and a block tied to one of 40-56
(head, query tile) pairs gives up the sharing of keys and values between blocks in flight that the streamed order has.) `AF3_FL_RB=0` for the
streamed bias.

## The gate's 6mrr cases at six seeds (2026-12-12): their RMSD is the seed's, their pLDDT is not

Several baselines were re-recorded today for 6mrr-type cases that "moved" 0.05-0.8 A at an unmoved pLDDT. Folded at seeds 0-5
(`--sequence=` 6MRR, CA RMSD to the crystal / pLDDT):

| model | seed 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Protenix-2 | 0.910 / 87.82 | 1.824 / 87.80 | 1.348 / 88.25 | 1.510 / 87.68 | 1.799 / 87.76 | 0.689 / 87.88 |
| Protenix-2, `--no-fp8` | 0.878 | 1.097 | 1.334 | 1.549 | 1.790 | 0.705 |
| Helico | 1.711 / 83.66 | 2.131 / 83.59 | 1.863 / 83.71 | 1.426 / 83.71 | 1.880 / 83.74 | 1.236 / 83.68 |
| OpenDDE v2 | 0.971 / 87.33 | 1.476 / 87.68 | 0.964 / 87.29 | 0.582 / 87.55 | 1.107 / 87.31 | 2.071 / 87.00 |

A 68-residue design whose sampled structure lands 0.6 to 2.1 A from the crystal depending on the seed, in the exact arm as
much as any other, with a pLDDT that holds to a few tenths. So for these cases the gate's RMSD at its one seed says only
"something in the arithmetic changed"; the pLDDT column is the one that carries information, and it has not moved under
any change taken today. (`protenix2-6mrr` 1.513 -> 0.674 A under the A100's MSA transition was this.)

**Not taken on the GH200: the A100's one-kernel MSA pair-weighted averaging (6a2d381, `msapwa.cuh`).** Cherry-picked with
its `smHolds` helper and run (the same seed moves 0.02-0.11 A, so it is on): 5CAJ with its 7,907-row alignment, warm trunk,
AlphaFold 3 136.1 -> 137.7-138.3 ms, Boltz-2 281.5 -> 284.5-286.4, Chai-1 430.5 -> 435.1. The A100 has it at -8.6% / -5%.
Here cuBLAS's batched product it replaces is already at this card's rate, and an mma.sync kernel with three blocks an SM
is not. A wgmma form is the open item for Hopper, not this one.

**The MSA averaging's two layout kernels in the source's order (2026-12-12).** `msaVToHeadsV` and `msaFromHeadsV` walked
their threads in the head-major order, so each thread took 16 bytes of a 128-byte line of the row-major side that seven
other blocks came back for. With the threads a position, a row, then the row's heads, a warp reads whole lines: Boltz-2 with
7,721 rows, `msaVToHeadsV` 12.3 -> 9.6 ms a fold (16 calls); `msaFromHeadsV` level (14.2 -> 14.05: its row-major side is
two streams, the gate and the output). Folds byte-identical (AlphaFold 3, Boltz-2, Chai-1); the trunk within its noise
(Boltz-2 279.7-281.8 ms for 279.9). Both are still 3-4x off the card's bandwidth for their bytes: the real fix is the
averaging reading the values where the projection wrote them, which the A100's `msapwa.cuh` does with mma.sync and loses
here - a wgmma form of that is the open item.

## Deep alignments on the GH200 (2026-12-12): where the trunk goes, and three things measured

The user's steer: a deep alignment is the real use, not single sequence. 5CAJ (261 tokens) with its 7,907-row alignment,
warm, `main` -> this branch (whole fold; trunk in brackets): AlphaFold 3 430.8 -> 359.2 ms (185.2 -> 133.7), Boltz-2 652.7 ->
533.4 (363.2 -> 272.8), Chai-1 707.6 -> 440.3 (512.2 -> 263.0), Protenix-2 737.2 -> 589.7 (462.4 -> 342.4), Mol-1 1,012.0 ->
958.7 (724.2 -> 698.6), OpenDDE v2 1,428.0 -> 1,368.1 (980.5 -> 993.9: its trunk is BEHIND main), ESMFold2 (ef2.1) trunk
202.3 -> 149.9. Against the same sequence alone the alignment adds 40 ms to AlphaFold 3's trunk (1,024 rows drawn), ~155 to
Boltz-2's (7,721 rows), ~120 to Chai-1's and ~160 to Protenix-2's: half of those trunks.

Boltz-2's extra kernels, ms a fold: the averaging's three (msaVToHeadsV 9.6, cuBLAS's batched product 19.8, msaFromHeadsV
14.2), the transition 14.2 (the A100's `fusedTransitionK`), the value/gate projection 12.9, the output projection 10.8, the
outer product 6.8 + 9.6, LayerNorm 4.5, keyMaskK 4.2. Protenix-2's: `fusedTransitionK<128>` 27.2, the batched product 11.2.

- **The averaging's intermediates are 256 channels wide, not 64** (8 heads of 32): v, the gate, the head-major copy, the
  product and the gated result are 1 GB each at 7,721 rows. So `msaVToHeadsV` (0.60 ms) and `msaFromHeadsV` (0.89 ms) ARE
  at this card's bandwidth for their bytes - a plain x *= sigmoid(gate) over the same bytes takes the same 0.83 ms in the
  fold. (I had them at "3-4x off" two sections up: wrong, from taking the width as 64.) What is left is not to
  materialise them: ~9 GB of passes a call for a 0.5 GB update.
- **Not taken: the product batched over the rows on v as written** (no layout passes; `cublasGemmStridedBatchedEx`, 7,721
  products of 32 x 261 x 261 a head). Right answer, 10x slower: cuBLAS runs it on a 32 x 32 WMMA kernel, 191 ms a fold.
  Boltz-2's trunk 270 -> 433 ms.
- **Not taken: the value projection a GEMM a head from a token-major copy of the normalised rows**, written straight into
  the head-major planes (no `msaVToHeadsV`). Byte-identical folds, and level: Boltz-2 268.7-271.6 -> 268.9-270.8 ms,
  AlphaFold 3 the same, Protenix-2 339-340 -> 353. cuBLAS's 32-column products cost what the layout pass saved.
- **TMA takes a permuted view.** A tensor map over v [s][j][c] with dims (c, s, j) and strides (row, token) - not nested -
  encodes and loads [j][s][e] tiles exactly (`t/perm.cu`, 16 KB boxes, 0 mismatches): a [K][N] tile of 64 = 2 rows x 32
  channels in 128-byte rows, which is what flash90's transposed-B product (`mmaO64`, `desc128`) reads. So a wgmma kernel
  can take W_h resident, stream v where the projection wrote it, and write the gated result where the output projection
  reads it - the averaging's three kernels in one. Not built yet; its ceiling is ~25 ms of Boltz-2's 270.
- **Taken: `keyMaskK` a warp a token** (a lane every 32nd row, a shuffle maximum) where a thread walked 7,721 rows of
  dependent loads: 0.26 ms a call -> under the profile's floor, bit-identical. The warm trunk moves inside its noise.

## The resident bias at an odd count of query tiles (2026-12-12): OpenDDE v2 was behind main with an alignment

Found from the deep-alignment table: OpenDDE v2's trunk with 5CAJ's alignment was 980.5 ms on main and 993.9 here. Its pair
attention had gone from main's `flashGrid2R` (148.5 ms a fold) to `flash90K<4, 3, bf16, 1, 32, false, true, false, true>` -
the gated models' resident-bias form, which takes query tiles in pairs - at 187.7. At 261 tokens that is five tiles, so one
padded. Protenix-2's trunk with / without the resident bias: 144 tokens (3 tiles) 92.1 / 89.0 ms, 176 102.4 / 99.0, 272 (5)
244.3 / 240.1, level at 192, 304, 320; and at even counts 208 (4) 140.9 / 146.4, 256 177.7 / 187.5, 336 (6) 343.0 / 358.7.
Now taken only at an even count. With 5CAJ's alignment: OpenDDE v2 996 -> 963 ms (ahead of main's 983), Protenix-2 337.9 ->
330.3, Mol-1 697.7 -> 693.0; 512 tokens unchanged; folds byte-identical; the gate passes unmoved. (Every size sweep so far
was in multiples of 16 from 64 to 336 or powers of two - 261 was in none of them. A real protein's length is.)

## The MSA averaging in one wgmma kernel: built as a test, not taken (`af3/test_pwa90.cu`)

W_h resident as K-major tiles (a warpgroup a tile of 64 query tokens), v streamed where the projection wrote it through
the permuted TMA view, the gated result written where the output projection reads it. Right to f16 rounding against a CPU
reference (relRMS 2.1e-4). At Boltz-2's shape, where the three kernels it replaces take 0.60 + 1.24 + 0.89 = 2.73 ms:

| | ms a call |
|---|---|
| the kernel, five tiles a block, three stages | 2.65 |
| ...without the gate (x 1) | 1.57 |
| ...without the epilogue at all | 1.33 |
| ...the stream alone (no products, no epilogue) | 0.68 |
| three tiles a block (v streamed twice), four to twelve stages, no epilogue | 1.98-2.00 |

- **The gate is what it cannot afford**: 1.1 ms of synchronous 4-byte loads of a gigabyte nothing asked for ahead. Read
  behind each chunk's products instead: 3.63 ms (worse). `prefetch.global.L2` one, two or four pairs ahead: 2.52 / 2.66 /
  2.73. It wants a TMA tile and a TMA store, 8-16 KB a warpgroup - and at 261 tokens W_h for five tiles is 200 KB of the
  227. Fewer tiles a block streams v twice and costs more than it frees.
- So the form fits to 256 tokens (four tiles, 128 KB of weights) and nowhere above, and its ceiling there is about a third
  of the three kernels. A deep alignment on a 200-residue protein is not the case to build a kernel for. Not taken.
- Two layout facts it cost an hour to find, for whoever writes the next transposed-B kernel: (1) `m64n64k16` with a
  transposed B does NOT read a [K][64 N] tile of 128-byte rows under `desc128` when A is a descriptor too - one-hot probes
  showed K rows 64 bytes apart and the second 32 columns nowhere I looked; (2) `m64n32k16` on [K][32 N] planes of 64-byte
  rows under the 64B swizzle and `desc64` (flash90's D = 32 form) is right first time. Use two N = 32 products.

## AlphaFold 3 at lengths that are not round (2026-12-12)

Trunk against main, warm, a prefix of one random sequence: 150 tokens 71.8 -> 57.7 ms (1.24x), 200 1.30x, 230 1.42x, 261
167.9 -> 121.1 (1.39x), 300 1.35x, 350 1.55x, 390 356.9 -> 257.4 (1.39x), 450 1.51x, 500 1.60x, 600 1.49x, 700 1.48x, 900
1.42x. So the ratio holds off the round sizes; what does not hold is the cost a pair: 1.38 us at 256 tokens and 1.78 at 261,
1.30 at 384 and 1.69 at 390 - a token past a multiple of 64 costs the trunk ~30%, on main as much as here.

256 -> 261, ms a fold: the pair attention 17.1 -> 29.9 (40.3 -> 70.4 us a call: five query tiles and five key tiles of 64
where 256 has four and four; every variant - resident bias or not, pairs or not, 8-bit keys or not - is 69-73 us there),
the triangle input 12.0 -> 15.9, cuBLASLt's FP8 contraction 4.4 -> 8.1, the attention's input 12.2 -> 14.4, the triangle
output 9.4 -> 11.3, and in the diffusion tok90K 27.4 -> 30.7.

**Not taken: skipping the last key tile's products past n** (their probabilities are exp(-inf) = 0, so the P V and row-sum
steps for 16-key groups beyond the sequence add nothing: at 261 tokens three of the tile's four). Byte-identical folds
(AlphaFold 3, Protenix-2, Chai-1) and SLOWER everywhere - 256 tokens 90.4 -> 94.0 ms, 261 121.1 -> 124.6, flash90K 70.4 ->
80.4 us a call: a loop bound known only at run time between wgmma products makes ptxas inject a warpgroup arrive and
serialise them (C7519 / C7520). The tail wants its own compile-time kernel variant (a narrower N for the last tile), not a
branch in this one. Open.
- **And its ceiling, before anyone builds the variant**: with the last key tile dropped altogether (a timing-only build,
  wrong answers) flash90K is 70.4 -> 60.9 us a call at 261 tokens and 207.2 -> 184.4 at 390: 4.1 and 9.6 ms a fold, 3.4% and
  3.7% of the trunk at the two worst lengths, less everywhere else (at 300 the tail is 44 keys of 64). A narrow-tail
  variant would get perhaps three quarters of that, in four template variants of four kernels. Not built: the query
  tiles' padding (five tiles of 64 for 261 queries), which no tail trick removes, is the larger half of the step.

**Where the 64-token step comes from, kernel by kernel (for whoever takes it on).** tin90K's tiles are 64 tokens of ONE pair
row: Lp x ceil(Lp / 64) of them - 1,024 at 256 tokens and 1,360 at 261 (Lp 272, five tiles a row, the fifth holding five
tokens), where the pair is 1,064 tiles' worth: its +33% (28.2 -> 37.4 us a call, 3.9 ms a fold). gin90K, toutg90K and
goutg90K step the same way (+18-20%). The transition does not step, and the reason is its tiling: transIn90SRK takes 128
consecutive pair ENTRIES, across row ends (L L / 128 tiles). The triangle input is as row-agnostic as the transition - a
LayerNorm and a projection an entry - so it could be tiled the same way, but its outputs are channel-major planes of
stride Lp with zero padding between rows, so a tile across a row end is two partial stores. That, not a tail trick, is
the change that would take the step out: ~3 ms a fold at 261 tokens for tin90K alone. Not built.

## The atom blocks' transition in one Hopper kernel (2026-12-12): `atomffn90ln.cuh`

A port of the H100 agent's ESMFold2 kernel (`ef2/src/atomffn90.cuh`): its products, stage ring and epilogue scratch kept,
the front end this family's (act += y x gate, a mean-centred LayerNorm, f32 scale and shift a row) and the back end the
deferred update (f16 rows the next block's normalisation adds). It replaces gatedAddAdaLnRowsK, the widening GEMM, swigluK
and the narrowing GEMM where the update is deferred and the hidden layer is plain: five of a step's six blocks for
AlphaFold 3, Protenix-2 and their kin; not Boltz-2 (its conditioned up-gate) nor Chai-1 (no residual).

The diffusion, warm: AlphaFold 3 200.7 -> 199.1 ms at 256 tokens, 259.7 -> 255.9 at 512; Protenix-2 220.1 -> 217.4 and 278.4
-> 272.6; Boltz-2 unchanged and identical. Same seed on 5CAJ with its alignment: AlphaFold 3 0.03 / 0.02 A, Protenix-2
0.03 / 0.10 A, pLDDT to 0.02. Baseline re-recorded for the four cases every rounding change moves (`protenix2-6mrr` 1.527
-> 0.662 A and `openbind0-6mrr` 1.708 -> 1.774 at unmoved pLDDT, `af3-kitchen-sink` 81.47 -> 84.32, `af3-glycan` 46.45 ->
45.86 - the last a 46-pLDDT case, which by the user's ruling is not evidence either way).

**Why it is only 1-2%**: 10.5 us a call for 2,112 atoms against ~12 for the four kernels. A block is 64 atoms and streams
ALL the weights (four chunks of 48 KB), so 33 blocks each fill 190 KB and 99 SMs sit idle. The form that would use them: a
block an (atom tile, chunk), read-only on act (the attention's add deferred to the next block's normalisation as the
transition's already is - adaLn2K has the `prevAtt` operands), four partial outputs summed there. Not built yet.

**tin90K's padding rows are not tiles either (2026-12-12)**, as in ESMFold2's triIn90W8K: a job's first call zeroes the a
and b planes and the tiles of rows L..Lp are not run (the form without the gating linear only: the one AlphaFold 3 and
Boltz-2 take). Folds byte-identical. The trunk, three runs each: 195 tokens 80.1 -> 78.5 ms, 261 119.1 -> 117.3, 150 level
(58.5 / 58.1). `AF3_TIN_ROWS=0` runs them. af3 and af2 gates unmoved. It takes the row half of this kernel's step at an
odd length; the column half (five tiles of 64 a row for 261 tokens) is the retiling described above.

**AlphaFold 3's own conditioning products e4m3 by default on Hopper (2026-12-12)**, the RTX PRO 6000 agent's rule (a8aeace:
only the bundle with no dialect flag but `translateConformers`), extended to this card. The diffusion 175.1 -> 173.1 ms at
128 tokens, 199.8 -> 196.7 at 256, 255.9 -> 252.0 at 512, 410.7 -> 402.3 at 1,024. 5CAJ with its alignment over six seeds:
0.02-0.04 A from `--no-fp8` with them and without, pLDDT 95.28 mean for 95.32 (exact 95.32). Protenix-2 byte-identical to
before (it does not take them). `AF3_COND8=0` for f16, `=1` forces any model. The gate: every case unmoved but `af3-glycan`
(45.86 -> 44.28), re-recorded - a 45-pLDDT case that reads 42.9-47.9 by seed in every arm on two cards.

**The contraction's planes to the next 32 at the tabled sizes, on Hopper (2026-12-12)**: ESMFold2's table (dev/ef2.md; the
same sizes at this family's 128 planes: 272 20 -> 18 us a call, 304 25 -> 21, 528 81 -> 65, 688 151 -> 105). Folds identical.
The trunk, table / 16: AlphaFold 3 261 tokens 115.9 / 117.5 ms, 300 130.1 / 132.8, 420 262.1 / 265.0, 520 448.9 / 454.6, 780
1,110.6 / 1,124.7 (-1.1 to -2.0%); Protenix-2 219.5 / 221.7, 264.1 / 261.9, 533.1 / 534.1, 912.6 / 921.8, 2,276.9 / 2,277.6;
Chai-1 166.7 / 167.5, 197.2 / 195.3, 389.5 / 392.8, 629.9 / 630.9, 1,516.0 / 1,530.2 (level to -1%, 300 tokens +1% on
both - in their noise). `AF3_LP32=0` for 16. af3 and af2 gates unmoved.
- (gin90K's step at an odd length is a WAVE, not padding: its tiles are 128 consecutive pair entries - 512 at 256 tokens,
  533 at 261 - so four waves over 132 SMs become five for 4% more pair: 28.9 -> 34.1 us a call. Three row tiles a block
  would make both three waves, but the e4m3 form's staging is 32 KB a warpgroup since the H100's three-buffer change and
  `Lay<3, 3, true, true>` is 243 KB of the 227: the launch is refused. Not pursued - it would undo that change's gain.)

**The fused atom transition for the up-gated models too (`atomFfn90LnK<true>`, 2026-12-12; the A100 agent's suggestion).**
Boltz-2's W1 is [a | b | u] and its gate swish(a) b u: a third weight tile a stage ([64 u][128 k], 16 KB), an `m64n64k16`
product beside the gate / value one, three stages for four (208 KB). Boltz-2's diffusion 234.3 -> 232.7 ms at 256 tokens,
306.0 -> 300.0 at 512 (-2.0%), 243.8 -> 242.5 on 5CAJ with its alignment. Eight seeds of 5CAJ with its alignment against
the GEMM path: pLDDT -0.04 mean (-0.12 to +0.01; the exact arm is +-0.09 from either), crystal RMSD within 0.07 A at every
seed, same-seed 0.05-0.68 A (Boltz-2 on this target moves that much under any rounding change). af3 and af2 gates
unmoved; sm_80 and sm_75 compile. `AF3_AFFN90_UP=0` keeps the GEMMs for these models.

**The denoiser step on two streams (2026-12-12; the RTX PRO 6000 agent's de6ba60, on by default on Hopper too).** Folds
byte-identical (AlphaFold 3, Chai-1, Boltz-2, Protenix-2 on 5CAJ with its alignment). The diffusion on this card: Chai-1
152.9 -> 129.7 ms at 256 tokens (-15%) and 200.7 -> 177.9 at 512 (-11%) - its no-residual blocks are the form that forks
most; Boltz-2 and Protenix-2 -0.5%; AlphaFold 3 level (196.7 / 197.5, 252.6 / 253.5). `AF3_FORK=0..3` chooses the forms.
af3 and af2 gates unmoved, served arms included.

**The trunk's single track on the second stream (2026-12-12; the A100 agent's 1705f64, on by default on Hopper too).** A
block's pair updates never read the single, so block b's single track runs beside block b + 1's pair updates. Folds
byte-identical (AlphaFold 3, Boltz-2, Protenix-2, Chai-1 on 5CAJ with its alignment). The warm trunk on this card, ms:

| | 128 tokens | 261 | 512 |
|---|---|---|---|
| AlphaFold 3 | 39.4 -> 33.9 (-14%) | 116.4 -> 111.1 (-4.6%) | 357.4 -> 356.9 |
| Boltz-2 | 49.4 -> 41.7 (-16%) | 146.9 -> 139.3 (-5.2%) | 449.1 -> 444.0 |
| Protenix-2 | 58.6 -> 52.7 (-10%) | 220.3 -> 212.6 (-3.5%) | 738.1 -> 730.5 |
| Chai-1 | 43.2 -> 43.8 | 167.2 -> 167.1 | 553.3 -> 554.1 |

AlphaFold 3 with 5CAJ's alignment 127.7 -> 123.2. `AF3_ST_FORK=0` for one stream. af3 and af2 gates unmoved, served arms
included. The single track is a chain of small launches that left most of the card idle - the largest trunk win at
small sizes since the kernels' size floors, and not a kernel.

🔴 **Two corrections to the last two hours (2026-12-12).**
- **The trunk's single track on the second stream is opt-in on Hopper again** (`AF3_ST_FORK=1`). I switched it on by
  default on the trunk's time alone (-14% at 128 tokens, -5% at 261). With it the DIFFUSION is 17 ms longer at 256 tokens
  (198.1 -> 214.9 ms, with or without the sampler's own fork), so the fold was 13 ms slower. Cause not yet found - the
  suspect is the one the RTX PRO 6000 agent named: `cublasSetStream` dropping the handle's workspace, so the denoiser's
  GEMMs choose other kernels after the trunk has used the side stream. Every "win" is now timed on the whole fold.
- **AlphaFold 3's e4m3 conditioning is the gates' product alone** (the RTX PRO 6000 agent's retraction, c2201d8): with the
  scale-and-shift product e4m3 the kitchen-sink job keeps its pLDDT and CA trace and loses ligand bond geometry (its
  eight-seed table: 0.0478 A in f16, 0.0532 with both, 0.0476 with the gates' product alone; exact 0.0469). The Hopper
  default I set an hour earlier was both. It is the harmless half now, and most of the speed went with the other:
  this card's diffusion 215.6 / 214.9 / 213.7 ms at 256 tokens for f16 / the gates' product / both (measured with the
  fork above still on), 410.4 / 408.1 / 404.2 at 1,024. `AF3_COND8=1` is both, `=0` neither.

**The trunk fork's cost on Hopper, as far as it was traced (2026-12-12).** Whole folds at 261 tokens, fork off / on:

| model | trunk | diffusion | fold |
|---|---|---|---|
| AlphaFold 3 | 115.5 / 111.3 | 210.1 / 226.5 | 338.3 / 350.0 |
| OpenBind-0 | 116.8 / 111.8 | 210.1 / 226.5 | 339.0 / 350.3 |
| Boltz-2 | 147.0 / 138.8 | 240.0 / 239.9 | 401.4 / 393.1 |
| Protenix-2 | 221.2 / 213.2 | 226.7 / 227.9 | 462.2 / 455.2 |
| Helico | 117.8 / 109.8 | 226.0 / 225.8 | 355.0 / 346.9 |
| Chai-1, IntelliFold-2 | level | level | level |

So it is a 2% win of the fold for Boltz-2, Protenix-2 and Helico and a 3.5% LOSS for the two models on AlphaFold 3's own
bundle - and only their diffusion, at every size from 128 tokens. What is known: the extra time is per step (+4.1 ms at
50 steps, +17 at 200, +33 at 400: 83 us a step); the step IS replayed from its captured graph in both arms; its kernels'
own times are the same in both (411 / 410 ms of per-step kernels); `AF3_COND8=0`, `AF3_FORK=0`, `AF3_AFFN90=0` and the
FP8 GEMMs off do not remove it. And these two models' diffusion is 16 ms FASTER than Helico's or Protenix-2's when the
fork is off - the fork takes away whatever gives them that. Not found. Opt-in on Hopper (`AF3_ST_FORK=1`) until it is.

## The ligand audit of the diffusion's FP8 forms (2026-12-12)

The kitchen-sink job at seeds 10, 42, 1-6 (as the RTX PRO 6000 agent ran it), mean ligand / nucleic bond deviation
(af3/bonds.py) and pLDDT, on this card at the commit of this note (the conditioning's gates' product e4m3 by default):

| arm | ligand (A) | nucleic (A) | pLDDT |
|---|---|---|---|
| exact (`--no-fp8`) | 0.0490 | 0.0399 | 78.30 |
| default | 0.0499 | 0.0393 | 77.31 |
| the attention output projection f16 (`AF3_OUT8=0`) | 0.0479 | 0.0389 | 77.52 |
| the transition's up / down f16 (`AF3_UP8=0 AF3_DOWN8=0`) | 0.0491 | 0.0379 | 77.63 |
| all of them and the conditioning f16 | 0.0480 | 0.0387 | 77.36 |

The default is 0.0009 A (2%) above the exact arm. The attention output projection is 0.002 A of it, on eight seeds of
eight (0.048 / 0.047, 0.051 / 0.049, 0.052 / 0.050, 0.050 / 0.046, ...) - the same product that cost ESMFold2 0.0075 A and
was switched off there (dev/ef2.md). Here it is a tenth of a seed's spread (0.042-0.054 in the exact arm) and the
default sits at the exact arm's level, so it stays on; it is the first thing to turn off (`AF3_OUT8=0`) if a ligand
case ever asks. The transition's products and the conditioning's gates do not show.

**The trunk fork's cost isolated to one ingredient (2026-12-12), not yet explained.** Test modes in the fork's place, the
diffusion at 256 tokens (198 ms without the fork, 214.5 with it): the single track split but on the main stream, with its
own scratch names or the usual ones - 198.0 / 198.1; the second stream, its events and the handle swap with NO work on
it - 198.1; one memset on the second stream - 198.0; **one 64 x 64 `cublasGemmEx` on the second stream's cuBLAS handle -
214.4**. So it is not concurrency, not the events, not the scratch: a GEMM through a second cuBLAS handle in the trunk
makes each later diffusion step of an AlphaFold-3-bundle model 83 us longer, with the same captured graph (242 nodes and
242 edges in both arms), the same kernels and the same kernel times (every kernel listed: `LF_PROFILE_TOP=1000`), and
the precomputed conditioning taken in both. Dialect models' steps do not move. The sampler's own fork uses that same
handle inside the step without the cost. Left opt-in; whoever finds what cuBLAS shares between handles has 2% of a
Boltz-2, Protenix-2 or Helico fold and 4 ms of an AlphaFold 3 trunk waiting.
- (More ruled out for the trunk fork's cost: in a warm batch both arms run one eager step and 199 graph replays a fold
  with the precomputed conditioning; none of `AF3_OUT8`, `AF3_UP8`, `AF3_DOWN8` removes the 17 ms - each adds its own on
  top. Helico's diffusion at 256 tokens is 214.7 ms, AlphaFold 3's 197.9 without the fork and 214.8 with it: the fork
  puts AlphaFold 3's step at a dialect's. With 242 nodes a step the difference is 0.34 us a node. On the A100 the fork
  does not touch the diffusion (the A100 agent's whole-fold table: 423.2 / 423.3 ms at 261 tokens), so this is this
  card's or this branch's.)

**Chai-1: one ESM-2 run a distinct chain sequence (2026-12-12; the A100 agent's 251b526).** A chain identical to an
earlier one copies its rows where the tower ran again. Not in the fold's printed clock (the tower runs in
`buildTargetFeat`): six homotrimers of 100 residues as one batch, 3.215 -> 3.02 s on the wall here, 33 ms a job; the
fold byte-identical; the af3 gate unmoved.

## 🔴 The trunk fork's cost found, and the fork back on in the form that does not pay it (2026-12-12)

One more test mode settled it: ONE plain kernel (not cuBLAS) launched EAGERLY on the second stream during the trunk is
enough - the diffusion 198.3 -> 214.6 ms at 256 tokens - while a GEMM on the main handle on the main stream is free
(197.8). So it was never the cuBLAS handle: on this card, once a second stream has run a kernel launched eagerly, every
later graph-replayed step on the main stream is slower (0.34 us a node, 83 us a step), for the rest of the fold. The
same launches RECORDED into a graph do not do it - which is why the sampler's own fork (made in an eager step, used only
in captured ones) never showed the cost. The dialects' steps were never faster to begin with.

So on Hopper the single track forks only inside a captured pass. The eager pass runs the same two halves on the main
stream, the second under the second stream's scratch names (a capture can neither make the stream nor grow a buffer;
without that the first capture died asking for `st.nrm@side`). Whole folds, three runs each, fork off / on: AlphaFold 3
338.1 / 336.2 ms at 261 tokens (640.7 / 639.4 at 512, 349.7 / 346.8 with 5CAJ's alignment), Boltz-2 400.9 / 397.8,
OpenBind-0 339.6 / 336.6, Chai-1 316.5 / 315.1; Helico and Protenix-2 level (Protenix-2's pass is never captured);
nothing below 200 tokens, where the pass is not captured either - the 14% of the trunk at 128 tokens that the eager fork
showed is not available here at any price so far. Byte-identical (four models, 5CAJ with its alignment); af3 and af2
gates and served arms unmoved. `AF3_ST_FORK=0` off; `AF3_ST_EAGER=1` the eager form, to reproduce the cost.

## Protenix-2's and Chai-1's fall at 3,072 tokens: the fused attention input was refused short of room (2026-12-12)

The H100 agent's observation: Protenix-2 is 1.50x of main at 2,048 tokens and 1.28x at 3,072. Here 1.52x and 1.31x (the
fold 36.8 -> 24.2 s and 107.4 -> 82.2 s). The profile at 3,072 has no `gin256K`: 21,360 chunked `layerNormK` launches and
8,016 f16 GEMMs in its place, and `flash90K` on its plain form (f16 keys and queries, no resident bias). The cause was
one condition: `g256 = ... && !streamNorm`, and `streamNorm` is `shortPair` - the short-of-room paths, which a 256-channel
pair takes from ~2,900 tokens on this card. But gin256 needs no normed copy at all and already takes its rows a chunk.
With it allowed there (`AF3_G256_STREAM=0` for the old path):

| 3,072 tokens | trunk | fold | against main |
|---|---|---|---|
| Protenix-2 | 78.8 -> 69.0 s (-12.4%) | 81.9 -> 72.0 s | 1.31x -> 1.49x |
| Chai-1 | 49.5 -> 43.4 s (-12.3%) | 52.3 -> 46.0 s | |

Checked where the models fold, with the short-of-room paths forced at 261 tokens (`AF3_TEST_SHORT_PAIR=1`, a test aid
added with this): 5CAJ with its alignment, the short path with gin256 is 0.04-0.08 A from the ordinary path and 0.03-0.23
A from the short path without it, pLDDT to 0.06 (Protenix-2 94.86 / 94.64, Chai-1 93.69 / 93.52); its trunk there is
-8%. af3 and af2 gates unmoved. Still open at 3K: the FP8 contraction is 1.17 us a pair a call there against 0.77 at
2,048 (cuBLASLt's tile; the padding table stops at 1,040).
- (The FP8 contraction at 3K is not a miss: standalone, 256 planes, cuBLASLt's first pick is its best at 2,048 / 2,560 /
  3,008 / 3,040 / 3,072 / 3,104 / 3,136 / 3,200 - 2.87 / 5.28 / 8.98 / 8.90 / 9.09 / 10.75 / 10.27 / 10.08 ms - and 3,072 is
  3.17x of 2,048 for 3.375x the products. The "1.17 against 0.77 us a pair" above is n cubed over n squared. And with the
  short-of-room paths forced at 261 tokens AlphaFold 3 runs the same pair kernels as on the ordinary path; its trunk is
  slower there (113.8 -> 184.0 ms) only by what a small fold pays for chunks and for not capturing its passes.)

## The scorecard on the real case, 12:58 on 2026-12-12 (GH200; 5CAJ at 261 tokens with its 7,907-row alignment, warm)

| model | main: trunk / diffusion / fold (ms) | this branch | fold |
|---|---|---|---|
| AlphaFold 3 | 184.7 / 232.6 / 430.3 | 126.7 / 209.1 / 347.6 | 1.24x |
| Boltz-2 | 363.4 / 272.5 / 652.6 | 260.9 / 241.9 / 516.9 | 1.26x |
| Protenix-2 | 459.4 / 257.7 / 734.6 | 314.9 / 228.2 / 557.0 | 1.32x |
| Chai-1 | 511.4 / 176.7 / 706.2 | 253.6 / 134.5 / 403.4 | 1.75x |
| ESMFold2 (ef2-fast, sequence alone, 261 residues) | 233.5 (stages summed) | 152.4 | 1.53x |
| ESMFold2 (ef2.1 with the alignment) | 393.6 | 267.4 | 1.47x |

## The denoiser's token transition: the widening and its SwiGLU in one kernel (tokup90.cuh, 2026-12-12)

A token block of every diffusion step was seven launches; three of them were the adaptive LayerNorm writing e4m3
(`gatedAddAdaLnVecK`), cuBLASLt's FP8 768 -> 3,072 GEMM and `swigluK`. `tokup90::tokUp90K` is the last two: a block of it is
one (64-row tile, 64-pair column chunk) - the tile's rows (48 KB) and the chunk's 128 weight rows (96 KB) whole in shared
memory by TMA, 24 `m64n128k32` e4m3 products, and since a thread's accumulators hold both members of a pair the SwiGLU is
done in registers and written e4m3 at x4 for the FP8 down projection. Same operands as the path it replaces.

- Standalone at 261 rows: LayerNorm 3.06 us, GEMM 5.35, SwiGLU 2.17; the fused widening + SwiGLU 5.9 (120 blocks, an SM each).
- **With the LayerNorm inside as well it is 22 us**, 17 of them the prologue: each of a tile's 24 blocks reads the tile's rows
  of five arrays (590 KB a block, 70 MB a call for 3 MB of data). Not that. And at 512 rows (192 blocks, two waves) the fused
  form is 9.7 us against 8.2, so it runs only where tiles x 24 <= the card's SMs: to 320 rows here.
- The fold, 5CAJ with its alignment (off / on, `AF3_TOKUP90`): AlphaFold 3's diffusion 209.2 -> 203.8 ms (the fold 347.5 ->
  341.8, -1.6%), Protenix-2's 227.4 -> 220.2 (555.2 -> 548.2). Boltz-2 (its transition reads the block's input) and Chai-1
  (not on the FP8 widening) do not take it and are level.
- Accuracy: 5CAJ at two seeds 0.02 A (AlphaFold 3) and 0.03-0.06 A (Protenix-2) from before, pLDDT to 0.02. Ligand bonds over
  eight seeds of 6MRR + GOL + SEP3 (83 tokens, where it runs): 0.0472 -> 0.0437 A, pLDDT 89.11 -> 89.07. (The kitchen-sink
  job is past 320 tokens and does not take it: its audit is identical to three places, as it must be.)
- Gates: af3 re-recorded - openbind0-6mrr moved 1.774 -> 1.711 A at pLDDT 83.51 and af3-glycan (pLDDT 44-46, not a case that
  folds) 44.28 -> 46.54; every other case inside its tolerance. af2 unmoved. sm_80 and sm_75 compile.
- Left: the same for ESMFold2's token blocks (the same 768 -> 3,072 shape, `swigluRowsHK`), and wider cards (more SMs) get
  it to more rows.

**The H100 agent's e4m3 MSA pair-weighted averaging (msapwa90.cuh, d10c196), measured here (2026-12-12).** 5CAJ with its
7,907-row alignment, `AF3_MSAPWA90` off / on: Boltz-2's trunk 260.1 -> 235.6 ms (the fold 516.8 -> 491.8, -4.8%), Chai-1's
253.9 -> 229.0 (404.0 -> 378.8, -6.2%); AlphaFold 3 and Protenix-2 do not take it (level, same-seed 0.00 A). Two seeds:
Boltz-2 0.10 / 0.21 A from before, pLDDT 95.14 -> 95.21 and 95.10 -> 95.04; Chai-1 0.05 / 0.10 A, pLDDT to 0.02. The ligand
audit says nothing about it: the only ligand jobs here have a two-row alignment and the kernel does not run on them (eight
seeds identical to three places) - a ligand case WITH a deep alignment is the fixture this branch lacks. af3 gate unmoved.

**tokup90 against the H100 agent's upSwiglu90K (af3/src/upswiglu90.cuh, neon-opt-h100 87b5514), the same idea built the
same hour - theirs is ahead at every size and is the default (2026-12-12).** Theirs is a 32-pair chunk a block (64 weight
rows, 48 KB, several blocks an SM) with a two-warpgroup form past 448 rows, so it has no "an SM a block" ceiling. Diffusion,
library / tokup90 / upSwiglu90K: AlphaFold 3 on 5CAJ with its alignment 209.2 / 203.4 / 198.9 ms, 390 tokens 233.9 / 234.1 /
225.0, 512 254.8 / 254.8 / 247.2, 1,024 408.2 / 408.0 / 390.1; Protenix-2 227.6 / 220.7 / 215.5, 252.3 / 252.4 / 241.8,
272.7 / 272.6 / 263.7, 424.9 / 425.9 / 405.1. Against the library path: 5CAJ 0.02 A (AlphaFold 3) and 0.03-0.06 A
(Protenix-2) at two seeds, pLDDT to 0.02; ligand bonds over eight seeds of the kitchen sink (which it now reaches) 0.0499
-> 0.0495 A. `AF3_UPSW90=0` falls back to tokup90 (to 320 rows), `AF3_TOKUP90=0` as well to the GEMM and swigluK. The
wiring here is mine around their header (their diffusion.cuh has diverged from this branch's).
(Gate: af3-kitchen-sink moved at its one seed, pLDDT 84.43 -> 83.70, ligand 0.045 -> 0.048 - over eight seeds it is 77.31 ->
77.52 with a per-seed spread of 67 to 82, and ligand 0.0499 -> 0.0495 A; re-recorded. ef2 and af2 unmoved.)

**The FP8 fused widening for the blocks whose transition reads the block's input (Chai-1, RoseTTAFold 3), 2026-12-12.**
Those blocks were left on cuBLASLt's f16 768 -> 3,072 GEMM (8.3 us a call in the profile) and swigluK: their adaptive
LayerNorm writes two outputs at the block's start, and only the one-output form had an e4m3 version. `gatedAddAdaLnVecK`'s
`E8B` writes the SECOND output e4m3 at x16, and the transition is upSwiglu90K (`AF3_NR8=0` for the f16 path). Chai-1,
off / on: 5CAJ with its alignment diffusion 134.6 -> 131.6 ms (the fold 377.7 -> 375.9; the transition already ran beside
the attention on the second stream there, which hides most of it), 512 tokens 177.2 -> 167.6 (770.9 -> 761.6). Three seeds
of 5CAJ 0.04-0.05 A from before, pLDDT to 0.02. Ligand bonds, 6MRR + GOL + SEP3 over 24 seeds: 0.0592 -> 0.0599 A (the first
eight 0.0571 -> 0.0582, the next sixteen 0.0602 -> 0.0608), pLDDT 84.88 both - a 1% shift under a per-seed scatter of
0.015; kept, and said here so it is counted against the budget. af3 gate unmoved; sm_80 and sm_75 compile.

**The fused widening's three-part form: Boltz-2's conditioned transition, silu(a) b u (upswiglu90.cuh's n96, 2026-12-12).**
Boltz-2 was the one model on the FP8 widening that upSwiglu90K did not take: its transition has a third factor, so it kept
cuBLASLt's 768 -> 4,608 FP8 GEMM (5.5 us) and `swigluK<UP>`. Added to the H100 agent's header: `wgmma m64n96k32`, a weight
tile of [32 swish, 32 gate, 32 up-gate] rows (`packUpW8(.., 3)`), and the third factor multiplied in the epilogue from the
same thread's registers 32..47 (`run3`; `AF3_UPSW3=0` for the GEMM). The two-part paths compile to the same code (AlphaFold
3's and ESMFold2's folds byte-identical to before). Boltz-2, off / on: diffusion 241.8 -> 230.3 ms on 5CAJ with its
alignment (the fold 487.3 -> 478.2), 299.4 -> 282.6 at 512 tokens, 478.1 -> 455.7 at 1,024.
Accuracy: Boltz-2 on 5CAJ is seed-sensitive whatever is changed - the FP8 widening it already had is 0.05-0.85 A from the
f16 one over five seeds - and the fused form is 0.06-0.60 A from the FP8 library path over eight, pLDDT 95.18 / 95.14 in the
mean. Ligand bonds over twelve seeds of 6MRR + GOL + SEP3: mean 0.0907 -> 0.0827 A (two outlying seeds, one of which it
loses), median 0.0780 -> 0.0800, pLDDT 91.39 -> 91.35. af3 and ef2 gates unmoved; sm_80 compiles.

## The scorecard on the real case, 15:05 on 2026-12-12 (GH200; 5CAJ at 261 tokens with its 7,907-row alignment, warm)

main's figures are the 12:58 table's (the same main build). Since 12:58: the fused FP8 widening + SwiGLU (the H100 agent's
upSwiglu90K, its three-part form for Boltz-2, the Chai-1 block's e4m3 second output), the H100 agent's e4m3 MSA averaging
and portable sampler fusions.

| model | main: fold (ms) | 12:58 | now: trunk / diffusion / fold | against main |
|---|---|---|---|---|
| AlphaFold 3 | 430.3 | 347.6 | 126.1 / 199.5 / 337.6 | 1.27x |
| Boltz-2 | 652.6 | 516.9 | 233.0 / 230.2 / 477.4 | 1.37x |
| Protenix-2 | 734.6 | 557.0 | 310.4 / 215.7 / 540.1 | 1.36x |
| Chai-1 | 706.2 | 403.4 | 228.4 / 131.7 / 375.5 | 1.88x |
| ESMFold2 (ef2-fast, sequence alone) | 233.5 | 152.4 | 144.8 | 1.61x |
| ESMFold2 (ef2.1 with the alignment) | 393.6 | 267.4 | 261.5 | 1.51x |

**The H100 agent's fused AlphaFold 3 atom blocks (5e33ff6: atomQkv90LnK, Transition2 / !deferAdd / NS > 1 inside
atomFfn90LnK), measured here (2026-12-12).** Diffusion before / after: AlphaFold 3 198.8 -> 197.7 ms on 5CAJ with its
alignment, 246.3 -> 241.4 at 512 tokens; Boltz-2 229.3 -> 228.1 and 283.2 -> 277.1; Protenix-2 215.6 -> 212.4 and 262.2 ->
259.0. 5CAJ at two seeds 0.02-0.04 A (Boltz-2 0.07 / 0.59, its usual spread). Ligand bonds: the kitchen sink over eight
seeds 0.0495 -> 0.0497 A, 6MRR + GOL + SEP3 0.0473 (0.0472 on the library path). Merged around this branch's own weight
packer (`packAtomFfnWUpLnK`). Gate: opendde_v2-6mrr moved 1.846 -> 1.783 A at pLDDT 86.85 / 86.81 - one of the 6MRR cases
that flips on any rounding change - re-recorded; the rest unmoved, af2 unmoved, sm_80 compiles.

**The MSA track's transition on the Hopper transition kernel where the track is 128 channels (trans90K's f32-rows form,
2026-12-12).** Protenix-2's MSA transition was `fusedTransitionK<128, .. float ..>`, 31.7 ms of its 313 ms trunk on 5CAJ
with its alignment (16 calls of 2.06 M rows): the Hopper kernel refused it because it reads and stores a bf16 pair by TMA.
`trans90K<3>` reads the f32 rows where they lie (two 16-byte loads a lane) and adds the update back from registers as
float2 stores - no raw tile kept, no TMA store (`tr90::runF32`; `TR90_F32=0` for the old kernel). Protenix-2, off / on, three
runs each: trunk 312.5 -> 305.0 ms, the fold 538.6 -> 531.3 (-1.4%).
- The two kernels on the SAME rows (a temporary check, removed): the updates agree to a relative 4.3-4.8e-6 in every block.
- And yet the fold moves 0.04-1.13 A between them over eight seeds at an unchanged pLDDT (94.79 -> 94.80 in the mean): this
  track's activations run to +-18,000 in Protenix-2's third block, and a rounding-order change there is amplified by the
  four recycles. A seed-to-seed spread to remember when judging Protenix-2 by one seed.
- Not for the 64-channel track (AlphaFold 3, Boltz-2): the kernel's shapes are fixed at 128 -> 2 x 512 -> 128.
- (Looked at on the way and left: the outer product mean's contraction on e4m3 operands looked like a wash by my estimate
  - a conversion pass over the operands costing what the faster product saves. The H100 agent built it with the operand
  written e4m3 by its producer, e52bb62, and it wins; taken next.)

**The H100 agent's FP8 outer product mean (e52bb62: gopm::inK8 + fp8GemmTN), its trunk parts taken and measured here
(2026-12-12).** 5CAJ with its alignment, `AF3_OPM8` off / on, trunk and fold: Boltz-2 232.9 / 474.9 -> 222.7 / 464.0 ms,
Protenix-2 303.4 / 529.3 -> 297.6 / 523.7, AlphaFold 3 126.3 / 335.2 -> 125.0 / 334.3; Chai-1 does not take it. Same seed:
AlphaFold 3 0.01-0.02 A, Boltz-2 0.10 / 0.75 (its spread). Ligand bonds on a job WITH the deep alignment - 5CAJ + its
alignment + ATP, eight seeds, the fixture this branch lacked (the H100 agent's): Boltz-2 0.0514 -> 0.0500 A at pLDDT 95.25 /
95.26, Protenix-2 0.0496 -> 0.0492 at 94.69 both. af3 and af2 gates unmoved, sm_80 compiles. Only gopmin.cuh and trunk.cuh
from that commit: its diffusion.cuh is their copy of work already here.

## The scorecard on the real case, 16:25 on 2026-12-12 (GH200; 5CAJ, 261 tokens, its alignment, whole warm fold)

| model | main | now | against main | for 2x |
|---|---|---|---|---|
| AlphaFold 3 | 430.3 | 334.3 | 1.29x | 215 |
| Boltz-2 | 652.6 | 464.0 | 1.41x | 326 |
| Protenix-2 | 734.6 | 523.7 | 1.40x | 367 |
| Chai-1 | 706.2 | 374.5 | 1.89x | 353 |
| ESMFold2 (ef2-fast) | 233.5 | 144.8 | 1.61x | 117 |
| ESMFold2 (ef2.1 + alignment) | 393.6 | 261.5 | 1.51x | 197 |

The user's bar (16:20): at least 2x of main. AlphaFold 3's diffusion is 198 of its 334 ms and 233 on main: no trunk work
reaches 2x there. Next: one persistent kernel a denoiser token block.

## One persistent kernel a denoiser token block: the mechanism measured, and what it can and cannot buy (2026-12-12)

The user's bar is 2x of main, and AlphaFold 3's distance from it is its diffusion: 24 token blocks a step, ~7 launches a
block, ~30 us a block. The idea: ONE launch a block (or a step), its stages separated by a barrier through a counter in
global memory instead of by launches. `af3/test_twophase.cu` is the smallest case of it - the adaptive LayerNorm (phase A:
a block takes rows b, b + grid, ..) and the fused FP8 widening + SwiGLU (phase B) in one kernel, 120 blocks, thread 0 of
each doing `__threadfence`, `atomicAdd`, and a `ld.volatile` poll until every block has arrived, the tile then read by TMA.
It is right (relRMS the same 6.9e-3 as the two launches: another SM's stores are seen through TMA after the barrier).
261 rows, us a call:

| form | us |
|---|---|
| two launches (LayerNorm 3.06, widening 5.90) | 8.98 |
| one launch, phase A a warp a row (24 channels a lane) | 9.06 |
| one launch, phase A three warps a row (8 channels a lane) | **8.01** |
| ... of which: the widening alone 5.96, the barrier +0.8, phase A's work +1.2 | |

So a merged launch saves ~1.0 us: the ~2 us a launch costs before its first instruction and after its last, less a
barrier's 0.8. The rest of a stage's time is NOT launch overhead - it is the operand round trip (a tile and a weight chunk
through TMA, ~2 us), the products (~1) and the epilogue (~1), and a barrier does not remove those.

**What that bounds.** A block's seven launches merged into one saves at most ~6 us of ~30 (and needs hand GEMMs at
cuBLASLt's speed for q/k/v, the two output projections, and the attention inside the same kernel): the token blocks' 143 ms
of a 261-token fold to ~115, AlphaFold 3 334 -> ~306 ms, 1.41x of main. A whole step as one kernel with every stage hand
written to ~3 us (2.2 of work, 0.8 of barrier) is ~0.5 ms a step: diffusion ~115 ms, the fold ~250, 1.7x. That is the
ceiling of this approach at this size, and it is not 2x: the step is ~170 stages that each depend on the last, and a stage
cannot be shorter than a round trip of its operands between the SMs.
- A hazard to carry if it is built: every block must be resident at once (grid <= SMs x blocks an SM), or the residents
  spin on a barrier the others can never reach.

**The first production piece of it, built and NOT kept: the adaptive LayerNorm as a phase of upSwiglu90K (2026-12-12).**
The normalisation written into the widening kernel as phase A (three warps a row, the kernel's blocks sharing the rows), a
64-bit counter a grid as the barrier, the grid held to `cudaOccupancyMaxActiveBlocksPerMultiprocessor x SMs` so every block
is seated. Byte-identical folds (AlphaFold 3 and Protenix-2, 0.00 A), and SLOWER: AlphaFold 3's diffusion 197.6 -> 204.9 ms
at 261 tokens and 241.7 -> 254.8 at 512; with the weight loads issued before phase A instead of behind the barrier, 203.8
and 254.0. Reverted. What differs from the standalone test that won (8.98 -> 8.01 us): that had ONE 384-thread block an SM;
upSwiglu90K seats four 128-thread blocks an SM (240 at 261 rows), and a block spinning on the barrier takes issue slots
from the three beside it that are still in phase A. So a barrier kernel wants one block an SM, which is the shape of the
reference below and not of this kernel.

**The megakernel the user pointed to (github.com/mirditalab/colabfold-cuda-kernels, MIT, read 2026-12-12).** Its
diffusion sampler is every step and every sample of a fold in ONE cooperative launch (`cudaLaunchCooperativeKernel`, the
grid = occupancy x SMs, 128 threads a block). What it does that this port's launch chain does not:
- **The barrier is `cg::this_grid().sync()`** between phases, and the cooperative launch is the residency guarantee I was
  building by hand.
- **A phase holds everything independent**, dealt round-robin over the grid (`Deal`: item i to block (start + i) mod
  grid): the single conditioning beside the atom encoder, the pair-logit GEMM beside a LayerNorm, and for blocks whose
  transition reads the block's input the q/k/v AND widening GEMMs in one phase, the down projection beside the attention.
- **One generic GEMM engine** for every product (bf16 operands, 128 x 128 / 128 x 96 / 96 x 96 / 64 x 64 tiles chosen by
  whole rounds over the grid, row gathers and SwiGLU / f32 epilogues inside), k streamed 32 a stage.
- An AlphaFold 3 token block is still seven phases there (adaLN | q/k/v | attention | out | adaLN | widening | down).
- No timings are in the repository. Mine for the mechanism: a barrier 0.8 us, a product phase ~3.5 us, a LayerNorm phase
  1.2: ~25 us a token block against today's ~30 by that arithmetic. Whether the whole sampler does better than that on
  this card needs it RUN here, not estimated.

**A whole token block as one cooperative launch, measured (af3/test_mega.cu, 2026-12-12).** Six of a block's seven stages
(both adaptive LayerNorms, q/k/v, the attention's output projection, widening + SwiGLU, down projection - not the
attention), each product stage a (64-row tile, column chunk) item a block with both operands whole in shared memory, one
384-thread block an SM, `cg::this_grid().sync()` between phases, 261 rows on a GH200:

| | us a block |
|---|---|
| the six stages as six launches of the same code | 33.7 |
| one cooperative launch | **26.6** |
| the same six stages in the fold today (cuBLASLt, upSwiglu90K, the LayerNorm kernels) | ~24.1 |

So the megakernel form is 21% ahead of ITS OWN stages launched one by one (1.2 us a stage, as test_twophase said) and
still behind today's chain, because today's stage kernels are better than the stages I can seat one-a-block: a product
stage here is 5.5-7.2 us launched, cuBLASLt's and upSwiglu90K's are 4.0-5.7.
- **What a product stage costs is its operands' way in**: a block's tile and weight chunk are 147 KB, and TMA delivers
  ~65-70 GB/s to an SM (98 KB in 1.4 us; the same per SM for upSwiglu90K's four small blocks an SM). The stage's bytes are
  17.6 MB for 2.6 MB of distinct data - a row tile is read by 24 blocks, a weight chunk by 5.
- A megakernel with stages as good as today's (several warpgroups a block, each an item) is ~0.8 us a stage ahead: ~25 us
  a block against 30, AlphaFold 3 1.29x -> ~1.4x. Measured from two directions now; not 2x at this size.
- **The lever this points at instead: the redundancy of those reads.** TMA can MULTICAST one L2 read into several blocks
  of a cluster. Tried next.

**TMA multicast within a cluster, measured (af3/test_mcast.cu, 2026-12-12): right, and worth ~10% of a stage where the
shapes allow.** The fused widening + SwiGLU, the grid 2-D (x a column chunk, y a row tile), blocks launched in clusters of
CX x CY (`cudaLaunchKernelEx`, `cudaLaunchAttributeClusterDimension`): a row tile read from L2 once a cluster row and
multicast into its CX blocks, a weight chunk once a cluster column into its CY (`cp.async.bulk.tensor ...
.multicast::cluster` with a CTA mask; every block's mbarrier up and expecting behind one `barrier.cluster` before anyone
issues; no trailing barrier needed - a block's own mbarrier holds it until every byte multicast into it has landed).
Same answer as the plain kernel in every shape. us a call, 256 rows (96 blocks) / 261 rows:

| form | 256 | 261 |
|---|---|---|
| no cluster | 5.78 | 5.75 |
| cluster 1 x 1 (the cluster launch alone, no multicast) | 6.16 | 6.44 |
| tile x2 / x4 / x8 | 6.00 / 5.84 / 5.80 | 6.23 / 5.89 / 5.84 |
| weights x2 | 5.88 | 8.18 * |
| tile x2 + weights x2 | 5.38 | 7.83 * |
| **tile x4 + weights x2** | **5.21** | 7.62 * |
| tile x2 + weights x4 | 5.24 | 8.50 * |

(* five row tiles padded to six or eight for the cluster: 144 or 192 blocks, a second wave.)
- A cluster launch costs ~0.4-0.7 us by itself, so the tile alone (x4, x8) only gets back to level.
- With both operands multicast the stage's L2 reads fall from 17.6 MB to ~7.4 and the call is 0.57 us shorter (-10%):
  **the reads are not most of it.** The same bytes still land in every block's shared memory; that delivery, ~65-70 GB/s
  an SM, is the bound, and multicast does not change it.
- Usable where the row-tile count divides by the cluster's CY without passing the SM count (256, 384, 512 rows; not 261):
  ~0.5 us of a product stage. Not built into the fold; the mechanism is in the test for whoever writes the next hand GEMM.

## The scorecard under the PUBLISHED protocol (GH200, 17:13 on 2026-12-12)

The figure the user showed (ColabFold-CUDA against stock and against the September kernels, an H100) measures: model
loaded, with MSAs, **11 passes, 200 steps, 5 samples** (RoseTTAFold3 50 steps; AF2 and ESMFold2 21 passes, 1 sample; Chai-1
with ESM2 off), geometric mean over 200-1,400 tokens. That is ~3x the trunk of this file's earlier scorecards and five
samples a diffusion step. Here, one size only so far - 5CAJ, 261 tokens, its 7,907-row alignment, `--recycles=10
--samples=5` (`--passes=21` for ESMFold2), warm, main / this branch, ms:

| model | trunk | diffusion | fold | fold against main |
|---|---|---|---|---|
| Chai-1 | 1,705.7 / 735.6 | 306.6 / 240.2 | 2,070.0 / 1,017.6 | **2.03x** |
| ESMFold2 (ef2.1 + alignment, 21 passes) | 1,136.7 / 686.4 | 156.6 / 92.9 (sampler) | 1,329 / 806 | 1.65x |
| ESMFold2-Fast (21 passes) | 365.5 / 226.0 | 156.6 / 94.4 | 530 / 327 | 1.62x |
| Protenix-2 | 1,214.5 / 751.8 | 455.9 / 360.7 | 1,728.4 / 1,149.9 | 1.50x |
| Boltz-2 | 996.8 / 593.3 | 480.1 / 406.9 | 1,531.6 / 1,040.7 | 1.47x |
| RoseTTAFold3 (50 steps) | 533.7 / 356.0 | 113.4 / 92.0 | 687.0 / 479.1 | 1.43x |
| OpenBind-0 | 502.3 / 332.0 | 434.0 / 348.1 | 973.7 / 709.5 | 1.37x |
| AlphaFold 3 | 497.8 / 330.6 | 407.0 / 346.2 | 942.2 / 706.4 | 1.33x |
| OpenDDE (384-channel pair) | 1,810.3 / 1,779.6 | 725.6 / 546.1 | 2,669.6 / 2,454.4 | **1.09x** |
| IntelliFold-2 (512) | 3,527.6 / 3,712.2 | 656.2 / 353.7 | 4,338.2 / 4,177.8 | **1.04x** (trunk 0.95x) |

- Under this protocol the trunk is 47-85% of a fold, so the trunk ratios (1.5-2.3x where the Hopper kernels run) carry it.
- **The two widest models have had nothing**: at 384 and 512 pair channels the trunk is `triangleOutK`, `triInGemmK`,
  `glu90K`, flash90K's plain form and cuBLAS - none of the 128- or 256-channel Hopper kernels - and it is 1.8-3.7 s of the
  fold. IntelliFold-2's trunk is 5% BEHIND main. This is where the missing factor is, not in AlphaFold 3's denoiser.
- (Two figures I first read off a summing script were wrong - ESMFold2-Fast "2.26x" and ef2.1 "1.05x"; the stage lines
  above are the measurement.)

**Past 256 pair channels the FP8 triangle multiplication loses on Hopper: off there (2026-12-12).** IntelliFold-2's trunk
was 5% behind main under the published protocol; its diff against main is `triInGemmK<512, e4m3>` twice at 130 ms where
main had `triInGemmK<512, bf16>` at 223.5, for an FP8 contraction 15 ms shorter. With the bf16 planes and the f16
contraction at C > 256 (`AF3_WIDE_FP8=1` for the FP8 form), 5CAJ with its alignment, 4 passes, trunk: IntelliFold-2 1,016.4
-> 991.5 ms, OpenDDE-v2 978.9 -> 961.4, OpenDDE 649.5 -> 641.4; Protenix-2 (256) untouched. The more exact path, so nothing
to audit; af3 and af2 gates unmoved. This is the small part: those trunks still run none of the Hopper pair kernels.

## This card's speed of light, measured (dev/probes/sol.cu, GH200, 2026-12-12)

The user's suggestion: bound each kernel by the hardware and look at the distance. The bounds, measured here:

| what | measured |
|---|---|
| tensor cores, f16 (wgmma m64n128k16, operands resident) | 490 T MAC/s = 981 TFLOPS (929 with one warpgroup an SM) |
| tensor cores, e4m3 (m64n128k32) | 981 T MAC/s = 1,962 TFLOPS (1,859 with one warpgroup an SM) |
| global memory | read 3.8 TB/s, write 3.65 TB/s |
| L2 -> shared memory by TMA | 93-113 GB/s an SM, 12.3 TB/s over 132 SMs |
| a launch (an empty kernel after another) | 1.45 us |

A kernel's bound is the larger of (its MACs / the tensor rate) and (its bytes / the rate of where they come from or go).

## The wide pair's triangle input on wgmma: tinw90K (af3/src/tinw90.cuh, 2026-12-12)

The first Hopper pair kernel for 384 and 512 channels (OpenDDE, OpenDDE-v2, IntelliFold-2). triInGemmK stages a 128 x 128
f16 tile of BOTH operands for every (row tile, weight tile); tinw90K keeps ONE e4m3 weight tile (C x 128 bytes) in a block
for its whole life and streams 64-row tiles of the LayerNorm'd plane (e4m3 at x16) past it through a three-stage TMA ring,
C / 32 `m64n128k32` products an item, a = proj sigmoid(gate) mask formed in registers and stored bf16 channel-major.
5CAJ with its alignment, 4 passes, old / new: IntelliFold-2's trunk 991.9 -> 920.8 ms (the kernel 223.5 -> 161.2 ms plus a
14.3 ms conversion pass still to fold into lnPlaneK), OpenDDE's 638.7 -> 610.0. Two seeds 0.02-0.04 A, pLDDT within 0.04;
ligand bonds over eight seeds of 5CAJ + its alignment + ATP: OpenDDE 0.0490 -> 0.0502 A at pLDDT 94.30 / 94.36,
IntelliFold-2 0.0505 -> 0.0497 at 93.52 / 93.48. af3 and af2 gates unmoved; sm_80 and sm_75 compile. `AF3_TINW90=0`.
- **Against the bound** (512 channels, 272 x 272 plane): 9.7e10 MAC a call = 0.099 ms at the e4m3 rate; bytes ~0.76 GB into
  the SMs (0.062 ms) and 0.23 GB written (0.062). Measured 0.38 ms a call: 3.8x the arithmetic's bound. An item is 1.97 us
  on its block where its products are 0.56: the one warpgroup does its epilogue (32 sigmoids a thread, the staging, two
  block barriers) with the tensor pipe idle. Next: two warpgroups a block, one in its products while the other stores.

## IntelliFold-2's trunk against the speed of light, kernel by kernel (GH200, 5CAJ with its alignment, 4 passes)

n = 261 tokens (n^2 = 68,121 pairs; the padded plane 272^2 = 73,984), 512 pair channels; bounds from the table above
(f16 490 T MAC/s, e4m3 981; 3.7 TB/s of global memory; 12 TB/s into the SMs). The bound is the larger of the two columns.

| kernel (calls a fold) | ms a fold | ms a call | MACs a call | arithmetic bound | bytes a call | bytes bound | x the bound |
|---|---|---|---|---|---|---|---|
| tinw90K<512>, triangle input (424) | 160.8 | 0.379 | 9.7e10 (e4m3) | 0.099 | 0.76 GB in, 0.23 out | 0.062 + 0.062 | 3.8 |
| triangleOutK<512>, triangle output (424) | 156.2 | 0.368 | 1.8e10 (f16) | 0.036 | ~0.29 GB | 0.08 | 4.6 |
| glu90K, pair transition (424) | 124.9 | 0.294 | 2.1e11 (e4m3 up, f16 down) | ~0.26 | 0.14 GB | 0.04 | **1.1** |
| flash90K plain form, triangle attention (424) | 121.4 | 0.286 | 1.8e10 (f16) | 0.037 | ~0.2 GB | 0.05 | **5.7-7.7** |
| cuBLAS f16, the attention's input projection (440) | 94.1 | 0.214 | 7.1e10 | 0.146 | 0.35 GB | 0.09 | 1.5 |
| cuBLAS f16, the triangle contraction (424 in three shapes) | 85.7 | ~0.20 | 1.0e10 | 0.021 | 0.23 GB | 0.06 | 3.3 |
| lnNormHeadsK<512> (636) | 34.9 | 0.055 | - | - | 0.14 GB | 0.04 | 1.4 |
| lnPlaneK<512> + planeE8K (424) | 31.3 | 0.074 | - | - | 0.18 GB | 0.05 | 1.5 |

- At their bounds the four far rows (triangle input, output, attention, contraction) would be ~125 ms where they are 524:
  the trunk 921 -> ~520 ms, 1.95x of main's 1,016. **That is where IntelliFold-2's missing factor is, and it is reachable
  arithmetic**: the transition (glu90K) shows a kernel can sit at 1.1x.
- The same four at 384 channels are OpenDDE's.

**tinw90K on two warpgroups, and what bounds it now (2026-12-12).** Each warpgroup its own two-stage ring and staging, the
second started once the first's products are out: the kernel 161 -> 132 ms a fold at 512 channels, byte-identical.
Cycle counters, an item of a warpgroup (3.2 us): products 40%, the gating-and-store epilogue 36%, the wait for its tile
14%, barriers 10%. Three warpgroups with one stage each: the same 132 ms - so not the tensor pipe (a third busy). The call
moves ~1 GB in 0.31 ms, this card's memory rate: the 38 MB plane is read once for each of the 20 weight tiles and those
reads are NOT served by L2 while 0.23 GB of planes are written through it. My bound above counted them at the L2 rate; at
the memory's it is 0.27 ms, and the kernel is at 1.15x of THAT. To go under it the roles must swap: row tiles resident,
the 2.5 MB of weights (which do stay in L2) streamed past them - one read of the plane a call.

**The H100 agent's wide triangle OUTPUT (toutw90.cuh, 11e1e0c), measured here.** 5CAJ with its alignment, 4 passes, trunk:
IntelliFold-2 900.6 -> 812.1 ms, OpenDDE 599.7 -> 548.9, OpenDDE-v2 873.3 -> 787.4 (its exact f16 form, `AF3_TOUTW90=2`:
842 / 565 / 812). One seed each 0.02-0.04 A; ligand bonds over eight seeds of 5CAJ + its alignment + ATP: OpenDDE 0.0502 ->
0.0495 A, IntelliFold-2 0.0497 -> 0.0496, pLDDT level. Gate: opendde_v2-6mrr moved 1.783 -> 1.877 A at pLDDT 86.81 / 86.82 -
a 6MRR case that flips with any rounding change - re-recorded; the rest and af2 unmoved; sm_80 compiles.

**The wide models under the published protocol after today's three changes** (11 passes, 5 samples, 5CAJ + alignment, fold
against main): IntelliFold-2 4,338.2 -> 2,698.9 ms, **1.04x -> 1.61x** (trunk 3,527.6 -> 2,238.4); OpenDDE 2,669.6 -> 2,168.4,
1.09x -> 1.23x (trunk 1,810.3 -> 1,502.7).

**tinw90K with e4m3 planes (opt-in, `AF3_WIDE_FP8=1`): right, and not the win it should be (2026-12-12).** With the planes
written e4m3 by the kernel itself the FP8 contraction comes back for the wide pairs at no conversion pass: IntelliFold-2's
contraction 41.9 -> 26.2 ms a fold, 0.02-0.04 A from the bf16 path. But `tinw90K<512, e4m3>` is 162 ms where the bf16 form
is 137, so the trunk is 820 against 811 (OpenDDE 552 / 547, OpenDDE-v2 792 / 784). Not the staging (a word a channel and an
unpick at the store, in place of single bytes: no change). What differs is the FP8 path's incoming direction: half the calls
read the mask and write the gating output at TRANSPOSED rows - 64 scattered rows a tile where the outgoing direction's are
one run. Left opt-in; the default is unchanged (byte-identical to the gated build). af3 gate unmoved.

**tinw90RK - the second form: row tiles resident, the weights streamed (2026-12-12).** What the memory bound asked for. Each
warpgroup holds one 64-row tile of the plane for all NT weight tiles; the weight tiles (2.6 MB in all - they stay in L2)
pass in a two-stage ring the two warpgroups share IN TURN (the first uses a stage and says so, the second uses it and
refills it), which also staggers them: one in its products while the other stores. The plane is read once a call. Folds
byte-identical to the first form. 512 channels: the kernel 132 -> 110 ms a fold (0.26 ms a call); IntelliFold-2's trunk
812 -> 792 ms, OpenDDE's 548 -> 532. `AF3_TINW_FORM=1` for the first form. af3 and af2 gates unmoved.
- Against the bound now: memory is out of the way (38 MB of plane, the weights from L2), so the arithmetic's 0.099 ms is
  the bound again and the kernel is at 2.6x. An item of a warpgroup is ~3.0 us: 0.6 of products, ~1.15 of epilogue, the
  rest waits. Next there: the conversion pass (14 ms a fold) into lnPlaneK, and the epilogue's arithmetic.

**The wide plane e4m3 straight from the LayerNorm (lnPlaneK's E8), 2026-12-12.** tinw90's operand was an f16 plane and a
conversion pass (14 ms a fold at 512 channels, and 76 MB written and read back a call). lnPlaneK writes it e4m3 at x16
itself where tinw90 will run. 5CAJ with its alignment, 4 passes, trunk: IntelliFold-2 792.6 -> 779.5 ms, OpenDDE 532.0 ->
521.6, OpenDDE-v2 751.7 (784.7 before today's second form). One seed 0.01-0.03 A (the plane is now rounded once, from f32).
Gate: opendde_v2-6mrr moved again, 1.877 -> 1.825 A at pLDDT 86.82 / 86.83 - the 6MRR case that flips with any rounding
change - re-recorded; the rest and af2 unmoved; sm_80 compiles.

**The wide models under the published protocol now** (11 passes, 5 samples, 5CAJ + alignment, the fold against main):
IntelliFold-2 4,338.2 -> 2,611.4 ms, **1.66x** (trunk 3,527.6 -> 2,153.7, 1.64x); OpenDDE 2,669.6 -> 2,089.8, **1.28x** (trunk
1,810.3 -> 1,427.9, 1.27x). This morning: 1.04x and 1.09x.

**The H100 agent's wide attention INPUT (ginw90.cuh, a34afb7: K8 / Q8 into flash90's gated path), measured here
(2026-12-12).** 5CAJ with its alignment, 4 passes, `AF3_GINW90` off / on, trunk: IntelliFold-2 779.8 -> 718.5 ms, OpenDDE
519.9 -> 471.5, OpenDDE-v2 753.8 -> 689.0; Protenix-2 untouched. One seed 0.03-0.06 A.
- **Ligand bonds, and one thing to weigh.** OpenDDE over eight seeds of 5CAJ + its alignment + ATP: 0.0500 -> 0.0507 A.
  IntelliFold-2 over 61 seeds: level (0.0510 / 0.0513 A over seeds 20-59, max 0.060 / 0.063) EXCEPT seed 4, 0.055 -> 0.164 A,
  every time - the H100 agent saw the same seed. With the queries left f16 (`AF3_GINW90_Q8=0`) seed 4 is 0.057 and the
  trunk 745.6 ms instead of 719.3. One seed in 61 does not prove the e4m3 queries are the cause of a class of failures, and
  does not disprove it; the fast form is the default here and this note is the record.
- Gate: opendde_v2-6mrr moved again (1.825 -> 1.917 A at pLDDT 86.83 / 86.85) - re-recorded; the rest and af2 unmoved.

**The wide models under the published protocol now** (11 passes, 5 samples, 5CAJ + alignment): IntelliFold-2 4,338.2 ->
2,426.7 ms, **1.79x** of main (trunk 3,527.6 -> 1,974.0, 1.79x); OpenDDE 2,669.6 -> 1,949.5, **1.37x** (trunk 1,810.3 ->
1,292.6, 1.40x).

## The protocol at 512 and 1,024 tokens (sequence alone; main / this branch, before ginw90), fold against main

| model | 512 | 1,024 |
|---|---|---|
| Chai-1 | 3,825.8 / 2,394.6 ms, 1.60x | 17,358.7 / 10,406.7, 1.67x |
| Protenix-2 | 4,573.4 / 2,734.1, 1.67x | 19,869.5 / 12,550.7, 1.58x |
| Boltz-2 | 3,074.3 / 2,011.3, 1.53x | 12,718.5 / 8,569.7, 1.48x |
| OpenBind-0 | 2,506.4 / 1,661.7, 1.51x | 10,186.7 / 6,903.1, 1.48x |
| AlphaFold 3 | 2,486.9 / 1,670.3, 1.49x | 10,140.5 / 6,890.7, 1.47x |
| IntelliFold-2 | 11,441.6 / 8,423.8, 1.36x | 52,327.2 / 37,729.9, 1.39x |
| OpenDDE | 8,550.9 / 6,668.3, 1.28x | 37,725.3 / 29,668.9, 1.27x |

Trunks 1.5-1.8x (the wide two 1.27-1.39x), diffusions 1.27-1.41x at five samples.

**One small job, launch to exit (the figure's start-up panel: 512 tokens, no alignment, 4 passes, 1 sample), GH200, s:**
AlphaFold 3 1.46 -> 1.14, Boltz-2 1.65 -> 1.27, OpenBind-0 1.44 -> 1.14, OpenDDE 3.70 -> 2.82, ESMFold2-Fast 0.95 -> 0.76
(main -> this branch, two runs each, within 0.1 s). The first-use weight packing the new kernels do does not show: the cold
job is 1.24-1.31x faster.

**tinw90RK's epilogue with the scale folded in (2026-12-12).** sigmoid(x inv) m inv written as fma(tanh(x hi), mh, mh), the
scale in the gate's argument and the mask: two multiplies fewer a value. The kernel 110 -> 106 ms a fold at 512 channels;
IntelliFold-2's trunk 718.5 -> 716.5 ms, OpenDDE's level; one seed each 0.00 A. af3 gate unmoved. Against its bound: 2.5x.

**The FP8 contraction back for the wide pairs, now that the input kernel writes e4m3 planes for nothing (2026-12-12).**
With tinw90RK the e4m3-planes form costs what the bf16 form does (106 ms a fold either way at 512 channels: the rows are
resident, so the transposed direction is no slower), and the contraction is cuBLASLt's FP8 one again. Default where tinw90
runs (`AF3_WIDE_FP8=0` for the f16 contraction). 5CAJ with its alignment, 4 passes, trunk: IntelliFold-2 715.3 -> 704.7 ms,
OpenDDE 471.0 -> 458.2, OpenDDE-v2 686.2 -> 672.7. Ligand bonds over twelve seeds of 5CAJ + its alignment + ATP: OpenDDE
0.0506 -> 0.0494 A (max 0.060 / 0.057), IntelliFold-2 0.0504 -> 0.0486 (0.059 / 0.057), pLDDT level. Gate: opendde_v2-6mrr
flipped again (1.917 -> 1.852 A at pLDDT 86.85) - re-recorded; the rest and af2 unmoved.
Under the published protocol now: IntelliFold-2 4,338.2 -> 2,396.1 ms, **1.81x** of main; OpenDDE 2,669.6 -> 1,914.2, **1.39x**.

## OpenDDE's trunk against the speed of light (384 pair channels, GH200, 5CAJ with its alignment, 4 passes: 458 ms)

| kernel (calls) | ms a fold | ms a call | bound a call | x the bound |
|---|---|---|---|---|
| flash90K, K8 / Q8 gated form (416) | 83.6 | 0.201 | ~0.054 (bytes; arithmetic 0.028) | 3.7 |
| glu90K, the transition's widening, bf16 (424) | 72.6 | 0.171 | 0.164 (8.0e10 MAC, f16) | **1.04** |
| tinw90RK<384>, triangle input (432) | 70.3 | 0.163 | 0.056 (5.5e10 MAC, e4m3) | 2.9 |
| ginw90K<384>, attention input (424) | 59.3 | 0.140 | ~0.06 | ~2.3 |
| toutW90Fp8K<384>, triangle output (424) | 40.1 | 0.095 | 0.055 (bytes) | 1.7 |
| cuBLAS bf16, the transition's DOWN projection (212) | 30.3 | 0.143 | 0.082 (4.0e10 MAC, f16) | 1.75 |
| cuBLAS, attention output projection (424) | 22.3 | 0.053 | ~0.03 | ~1.8 |
| cuBLASLt FP8, triangle contraction (424) | 20.1 | 0.047 | ~0.03 | ~1.6 |

- The transition is the widening AT its f16 bound, then a [rows, 1,536] bf16 intermediate (209 MB written and read back a
  call) and a second GEMM at 1.75x: 115 ms of the trunk by `--stages`, a quarter of it. One kernel that keeps the gated
  slice on the SM (as tr90 and ESMFold2's transIn90 do at 128 and 256 channels) has a bound of ~0.16 ms a block with an
  e4m3 widening against today's 0.34: the largest thing left in the wide trunks, and exact in its second half.
- **Tried first, the cheap way, and left OPT-IN (`AF3_GLU_DOWN8=1`):** glu90K writing the gated activation e4m3 at x4 (it
  runs to 0.1-0.4 rms, ~130 at most) and cuBLASLt's FP8 GEMM into the pair with the residual as its beta. Trunk, 4 passes:
  OpenDDE 457.6 -> 443.9 ms, IntelliFold-2 705.6 -> 679.6, OpenDDE-v2 670.0 -> 648.8 (-3 to -3.7%). But over twelve seeds of
  5CAJ + its alignment + ATP BOTH models slip on BOTH measures: pLDDT 94.37 -> 94.30 and 93.53 -> 93.45, ligand bonds
  0.0494 -> 0.0511 A and 0.0486 -> 0.0508 (+4%). Small, consistent, and on top of four other 8-bit forms in the same trunk
  today: not the default. The fused kernel gets more and loses nothing in the down projection.

**A correction to the wide transition's bound above.** "~0.16 ms a block" for a fused wide transition assumed an e4m3
widening. Kept exact (f16 both halves) its arithmetic is 0.164 + 0.082 = 0.246 ms a block at 384 channels against today's
0.314 (glu90K 0.171 at its bound + cuBLAS 0.143), and 0.44 against 0.51 at 512: a fused EXACT kernel is worth ~14 ms of
OpenDDE's 458 ms trunk and ~20 of IntelliFold-2's 680 - 3% - for a kernel whose output accumulators do not fit one
warpgroup's registers at these widths (192 / 256 a thread: two warpgroups holding half the columns each, the gated slice
staged between them). Not started: the gain is the intermediate's bytes only. The 7% is in an 8-bit widening, and the
8-bit down projection has just shown what that costs here.

## AlphaFold 3's trunk (128 pair channels) against the speed of light (GH200, 5CAJ + alignment, 4 passes: 124 ms)

n^2 = 68,121 pairs, four 32-wide heads. Bounds: f16 490 T MAC/s, e4m3 981, 3.7 TB/s; and a third term these kernels need -
the elementwise work (a softmax's exponentials, a LayerNorm, a gate): ~2.4e13 thread-instructions a second over the card.

| kernel (calls) | ms a fold | ms a call | arithmetic | bytes | elementwise | x the largest |
|---|---|---|---|---|---|---|
| flash90K, triangle attention (424) | 28.4 | 0.067 | 0.009 (4.6e9 MAC) | 0.015 (55 MB) | ~0.024 (7.1e7 scores) | 2.8 |
| goutTrans90K, attention out + transition (212) | 18.4 | 0.087 | 0.030 (1.45e10 MAC) | 0.014 | - | 2.9 |
| gin90K, attention input (424) | 14.5 | 0.034 | 0.009 | 0.018 (69 MB) | - | 1.9 |
| tin90K, triangle input (424) | 14.2 | 0.034 | 0.012 | 0.015 | - | 2.2 |
| toutg90K, triangle output (424) | 11.4 | 0.027 | 0.002 | 0.019 (72 MB) | - | 1.4 |
| cuBLASLt FP8 contraction (424) | 7.1 | 0.017 | 0.003 | 0.010 | - | 1.6 |

- The six are 94 of the trunk's 124 ms; at their bounds ~42. So the 128-channel trunk has ~50 ms in it on paper (it would be
  2.6x of main's), most of it in the attention and the fused transition.
- But where the wide transition (glu90K) reaches 1.04x, these are at 2-3x for a reason the three terms do not capture: at
  128 channels a tile's products are short (8 k-steps), so a block's time is its LayerNorm, its epilogue and its waits -
  the same shape tinw90RK showed (products 40% of an item). Wider tiles a product, not faster products, is the lever, and
  the register budget (64 K a block) is what stopped that when these were written.
- Boltz-2 and OpenBind-0 run the same six (Boltz-2: 142 of 216 ms).

**The H100 agent's FP8 wide transition (af86192: lnPairE4K + glu90Fp8K + an FP8 down projection at x2), measured here
(2026-12-12 22:00) - and where my own attempt went wrong.** My opt-in `AF3_GLU_DOWN8` quantised the gated activation at
x4: e4m3 tops out at 448, so that clips at 112, and I had MEASURED its peaks at ~130. Their x2 does not clip. 5CAJ with its
alignment, 4 passes, trunk, `AF3_GLU90_FP8` off / on: OpenDDE 459.9 -> 405.3 ms, IntelliFold-2 706.1 -> 607.4, OpenDDE-v2
673.9 -> 582.1 (with a bf16 down projection, `AF3_GLU90_DOWN8=0`: 417 / 634 / 606). One seed 0.02-0.05 A.
- Twelve seeds of 5CAJ + its alignment + ATP, off / on: OpenDDE ligand bonds 0.0505 / 0.0505 A (max 0.056 / 0.055),
  **pLDDT 94.38 / 94.21**; IntelliFold-2 0.0480 / 0.0490 A (max 0.056 / 0.054), pLDDT 93.53 / 93.56. So the ligand slip of my
  x4 form is gone; OpenDDE gives up 0.17 pLDDT (twelve seeds, the same sign in the bf16-down arm: 94.28). Kept, and on the
  record: today's wide-pair 8-bit forms together cost OpenDDE ~0.15 pLDDT on this target.
- af3 and af2 gates unmoved; sm_80 compiles.

**The wide models under the published protocol now** (11 passes, 5 samples, 5CAJ + alignment): IntelliFold-2 4,338.2 ->
2,107.4 ms, **2.06x** of main (trunk 3,527.6 -> 1,670.8, 2.11x); OpenDDE 2,669.6 -> 1,761.2, **1.52x** (trunk 1,810.3 ->
1,109.5, 1.63x). This morning they were 1.04x and 1.09x.

**The H100A agent's shortened last key tile (099398d) on a GH200, and its triIn90W8K scale fold (bc5d060).** flash90K's
Q8 / K8 form takes a last tile of 1-16 live keys on m64n16k32: its dispatch was held to the H100 PCIe's 114 SMs; A/B'd here
(`AF3_FLASH_TAIL=0 / 1`) and let in at 132. Protocol (11 passes, 5 samples), 5CAJ + alignment, trunk: AlphaFold 3 330.8 ->
323.2 ms, Boltz-2 593.8 -> 583.0, Protenix-2 739.6 -> 737.2; the folds byte-identical. bc5d060 (my tinw90 gate-scale fold
carried into ESMFold2's triIn90W8K): byte-identical, ef2-fast's trunk at 21 passes 219.7 -> 213.7 ms at 261 residues and
708.3 -> 678.3 at 512, ef2.1's 604.9 -> 591.9. All gates unmoved.

## The other group's figure (shown by the user, 2026-12-12): what the 4x is against

Their bars "over ColabFold-CUDA": Chai-1 4.0x, RoseTTAFold3 2.9x, OpenDDE 2.6x, Boltz-2 2.6x, OpenBind-0 2.6x, ESMFold2
2.2x (geometric mean 2.8x) - a warm forward pass at their preprint's settings, a geometric mean over sizes to 1,400 tokens
"at which we partly tuned", accuracy tests pending, ESMFold2 "five samples against its one". **Their baseline is commit
28175e1 (2026-12-09), 159 commits behind main**; this file's ratios are against main as of 2026-12-10 (1063c96), at 261
tokens. The figure's bars for this branch (2.0 / 1.4 / 1.1 / 1.5 / 1.4 / 1.7) are this afternoon's; now: Chai-1 2.05x,
RoseTTAFold3 1.43x, OpenDDE 1.52x, Boltz-2 1.48x, OpenBind-0 1.38x, ESMFold2.1 1.84x. To be measured next: this branch
against 28175e1 itself, and at more sizes.

## 🔴 CORRECTION and the scorecard against 28175e1, the other group's baseline (GH200, 22:10 on 2026-12-12)

**IntelliFold-2's "2.06x" above is wrong.** The main figure I used for it (4,338.2 ms at 17:10) was inflated - re-measured,
main (1063c96) is 3,363.0 ms and 28175e1 is 3,351.3; that one measurement, and the branch's 4,177.8 beside it, were most
likely taken with a backgrounded gate still on the card. Every "IntelliFold-2 ... of main" ratio in this file from 17:13
on should be read against 3,363: 1.04x -> 1.00x, 1.61x -> 1.25x, 1.79x -> 1.39x, 1.81x -> 1.40x, 2.06x -> **1.60x**. The
other models' main figures reproduce on 28175e1 to within 0.3%.

Published protocol (11 passes, 200 steps, 5 samples; RoseTTAFold3 50 steps; ESMFold2 21 passes, 1 sample), 5CAJ at 261
tokens with its alignment, warm, 28175e1 / this branch, ms:

| model | trunk | diffusion | fold | fold against 28175e1 | the other group's bar |
|---|---|---|---|---|---|
| Chai-1 | 1,703.3 / 722.5 (2.36x) | 306.0 / 230.8 (1.33x) | 2,066.6 / 994.0 | **2.08x** | 4.0x |
| ESMFold2 (ef2.1 + alignment) | 1,136.5 / 590.4 (1.92x) | 157.0 / 90.6 (1.73x) | 1,358.2 / 704.7 | **1.93x** | 2.2x (five samples against one) |
| ESMFold2-Fast | 367.5 / 215.6 (1.70x) | 156.6 / 93.0 (1.68x) | 535.6 / 317.5 | 1.69x | |
| IntelliFold-2 | 2,787.4 / 1,668.2 (1.67x) | 433.8 / 358.1 (1.21x) | 3,351.3 / 2,100.2 | 1.60x | |
| Protenix-2 | 1,213.5 / 737.9 (1.64x) | 454.4 / 351.6 (1.29x) | 1,726.4 / 1,126.2 | 1.53x | |
| OpenDDE | 1,810.0 / 1,108.8 (1.63x) | 726.2 / 544.4 (1.33x) | 2,669.1 / 1,760.0 | 1.52x | 2.6x |
| Boltz-2 | 997.4 / 583.1 (1.71x) | 478.5 / 400.4 (1.20x) | 1,530.3 / 1,024.0 | 1.49x | 2.6x |
| RoseTTAFold3 | 532.2 / 348.8 (1.53x) | 112.6 / 88.0 (1.28x) | 684.4 / 467.7 | 1.46x | 2.9x |
| OpenBind-0 | 501.5 / 325.0 (1.54x) | 435.0 / 338.1 (1.29x) | 973.5 / 692.2 | 1.41x | 2.6x |
| AlphaFold 3 | 498.1 / 323.9 (1.54x) | 406.4 / 339.9 (1.20x) | 941.9 / 693.1 | 1.36x | |

- 28175e1 and the main these notes used are the same speed (within 0.3% on every model): the baseline is not what
  separates us from the other group's bars. Geometric mean over their six: 1.63x here against their 2.8x.
- The distance is in both halves: trunks 1.5-2.4x, diffusions 1.2-1.3x at five samples.
- A lesson to keep: a main figure taken once is taken once. Re-measure the baseline beside every scorecard.

## The other group's protocol in full, and this branch against 28175e1 at five sizes (GH200, 22:15-22:50 on 2026-12-12)

Their settings, as relayed by the user: 11 trunk passes, 200 steps, 5 samples, no templates; ESMFold2 21 passes (134 of the
200 steps run), one sample for ours; RoseTTAFold3 50 steps, no early stopping; **Chai-1 11 passes, two denoiser calls a
step, no ESM embeddings**; MSA rows as upstream (our defaults: all for Chai-1, to 8,192 Boltz-2, 1,280 OpenDDE, 1,024 the
others); two homomers a size from 200 to 1,400 tokens in steps of 200 (ESMFold2 to 1,000), MSAs of about 7,500 and 9,300
rows; a warm trunk + diffusion + confidence on an H100 SXM, a geometric mean over sizes.

- 🔴 **Chai-1 was the one row I had run differently**: `--recycles=N` is N passes for Chai-1 (N + 1 for the rest), and our
  default sampler makes ONE call a step. Theirs is `--recycles=11 --chai-second-order`.
- **Chai-1's ESM2 cannot be switched off in `cf-af3`, and is not in the figure it prints**: the tower runs in
  `buildTargetFeat`, before `foldStart` (af3.cu), so "total" excludes it on the baseline and the branch alike. (I first
  wrote that it sat inside the trunk's timer - wrong; the H100A agent had it right. The `embed` stage, 45 ms at 261
  tokens, is the trunk's own embedding.) Timed from the job's submission instead, the H100A agent reads 2.15x against
  2.20x on its card: either way it explains nothing of a 4.0x.
- Inputs here: 5CAJ as a homomer of one to five chains, each with its 7,907-row alignment - 261, 522, 783, 1,044, 1,305.

Whole fold, 28175e1 / this branch (a12084e), the ratio at each size and its geometric mean:

| model | 261 | 522 | 783 | 1,044 | 1,305 | geomean | their bar |
|---|---|---|---|---|---|---|---|
| Chai-1 (11 passes, two calls) | 1.95 | 2.07 | 2.17 | 2.17 | 2.13 | **2.10x** | 4.0x |
| ESMFold2 (ef2.1) | 1.92 | 1.80 | 1.84 | 1.77 | 1.78 | **1.82x** | 2.2x (five samples against one) |
| OpenDDE | 1.52 | 1.49 | 1.52 | 1.51 | 1.49 | **1.51x** | 2.6x |
| Boltz-2 | 1.49 | 1.45 | 1.44 | 1.47 | 1.48 | **1.47x** | 2.6x |
| RoseTTAFold3 | 1.46 | 1.38 | 1.40 | 1.42 | 1.42 | **1.42x** | 2.9x |
| OpenBind-0 | 1.40 | 1.37 | 1.40 | 1.43 | 1.43 | **1.40x** | 2.6x |

Geometric mean of the six: **1.60x** against their 2.8x. Chai-1's halves: trunk 2.34x, diffusion (two calls) 1.28x.
The ratios are flat across size: 261 tokens is a fair proxy, and nothing here is a small-size artefact.
Chai-1 in ms, baseline / branch: 2,533.9 / 1,299.3 at 261; 52,155 / 24,483 at 1,305.

**The H100A agent's gated 64-channel short tail and one-launch wide transition (5e1ac52) at 132 SMs; a one-wave token
attention tried and not kept (22:55).** 5e1ac52's second short-tail dispatch was held to 114 SMs; let in through
`shortTail()`. Protocol, 5CAJ + alignment, `AF3_FLASH_TAIL=0 / 1`: IntelliFold-2's trunk 1,670.2 -> 1,636.2 ms (fold 2,105.8
-> 2,069.4), byte-identical; its `rowsPer` change (a short last tile sharing the body's launch) took OpenDDE's trunk
1,108.8 -> 1,102 ms. af3 gate unmoved. **Not kept**: tok90K with two query tiles a block, two blocks an SM and ONE
query/gate slot, so five samples of 261 tokens (400 one-tile items for 264 seats) become 240 single-item blocks - one
wave. Dispatched and byte-identical, and level to slower: diffusion AlphaFold 3 337.9 / 340.6 / 339.8 / 340.7 ms (off / on
/ off / on), Boltz-2 399.7 / 404.1 / 400.9 / 403.1. The second wave was not the cost; a block with two warpgroups of
queries delivers its keys no faster than two blocks do. The call stays at 14 us against a ~2 us bound.

**The H100 agent's e4m3 grid-attention output and its gated short key tiles (3cf7767) on a GH200 (23:04).** flash90K writes
its output in e4m3 (x8) and the output projection runs as an FP8 GEMM on the 64-channel-head models (`AF3_GRID_OUT8=0`
off); its gated short-key dispatch comes in through `shortTail()` at 132 SMs. Protocol, 5CAJ + alignment, fold, off / on:
IntelliFold-2 2,076.7 -> 2,029.5 ms (trunk 1,641.6 -> 1,595.3), OpenDDE 1,730.4 -> 1,717.1 (and 1,754 before the short
keys), Protenix-2 1,119.1 -> 1,102.3 (1,126 before), Chai-1 986.2 -> 966.2; Boltz-2 and AlphaFold 3 untouched (0.00 A).
The same seed: 0.03 / 0.04 / 0.68 / 0.17 A, pLDDT within 0.04. Ligand bonds, 5CAJ + alignment + ATP, ten seeds, off / on:
IntelliFold-2 0.0495 / 0.0498 A (max 0.054 / 0.062), OpenDDE 0.0510 / 0.0518 (0.055 / 0.060), Protenix-2 0.0493 / 0.0490
(0.053 / 0.061), Chai-1 0.0462 / 0.0480 (0.061 / 0.061); pLDDT within 0.06. af3 gate passes with no baseline re-recorded.
Against 28175e1 at 261 tokens now: IntelliFold-2 1.65x, Protenix-2 1.57x, OpenDDE 1.55x.

**Tried and not kept (23:30): the hand f16 q/k/v/g product at five samples.** AlphaFold 3's denoiser at five samples still
takes the library for its 1,305 x 768 -> 3,072 projection: 12.0 us a call, 4,800 calls, 57.5 ms of a 691 ms fold (3.08e9
MACs: 6.3 us at the f16 pipe's rate, 3.1 at e4m3's). `dgemm90::runF16Qkv` let in for the token path and to 1,536 rows
(`launchF16Ct<2, 256, 4, 1>`): byte-identical and SLOWER, diffusion 338.1 / 375.5 / 337.2 / 376.0 ms (off / on / off / on) -
about 20 us a call. At one sample (261 rows) it is level, 194.4 / 193.8. The library is at 52% of the pipe here; what
would beat it is an e4m3 form (x from the AdaLN's second output), worth perhaps 17 ms at an accuracy cost not yet measured.
Protocol profile of AlphaFold 3 at this commit, ms of 714: flash90K 71.7 (1,184 calls, 60.6 us), tok90K 68.8 (14.3 us),
the q/k/v/g GEMM 57.5, goutTrans90K 51.3, fp8CtK 48.2 (5.0 us), gin90K 40.6, tin90K 40.2, upSwiglu90K 37.7 (7.9 us), toutg90K
32.3, atomFfn90LnK 28.2, the two AdaLNs 37.0.

**Tried and not kept (23:45): an e4m3 q/k/v/g product in the denoiser at five samples.** The AdaLN writes its output e4m3
at 16 (`ADALN_E8`; only this projection reads it) and `fp8CtK<192, 6>` takes 1,305 x 768 -> 3,072. AlphaFold 3 under the
protocol, off / on / off / on: diffusion 337.3 / 332.2 / 337.3 / 330.8 ms - 1.2 us of the library's 12 a call, not the 6 the
MAC count offers (the kernel's twelve k-steps a block are its latency, as for the down projection at 5.0 us) - and pLDDT
95.40 -> 94.95, the same seed 0.40 A. Six milliseconds for half a point: no.

## The pair attention's bias resident past 512 tokens (GH200, 00:10 on 2026-12-13)

**Where length is decided.** Boltz-2 at 1,044 tokens under the protocol (5CAJ x 4 with alignments): 11,416 ms, of which the
streamed flash90K (two rows x two query tiles a block, four stages) is 3,985 ms - 35.5%, 1.26 ms a call. Its speed of light
on this card, per call at 1,044 tokens:
- products: scores 1.46e11 MACs e4m3 (148 us at 981 T MAC/s), values 1.46e11 f16 (297 us), the row sums ~74: ~520 us of the
  tensor pipe;
- arithmetic: per 64-key tile and thread 8 bias loads, 16 max, 16 subtract, 16 f16x2 exponentials = 52 instructions; 302 K
  stages x 512 threads x 52 = 8.0e9 thread-instructions = ~335 us at 2.4e13 a second;
- delivery: 9.1 GB of bias and 7.1 GB of keys and values through TMA from L2 (12.3 TB/s over 132 ports: 1.3 ms if it were
  the only path - it is not: the ablation below says the bias's bytes are a small part).
The pipe and the arithmetic share a warp's time, so ~0.85 ms is the floor of this design; the kernel is at 1.5x of it.

**The change.** A (head, query tile)'s bias is the same for every row, and to 512 tokens a block already keeps it (RB). The
layout takes its bias tiles as a parameter (`BT`): four rows x one query tile, three stages, 13 key tiles = 832 tokens in
231 KB. Byte-identical. Protocol folds, 5CAJ homomers with alignments, `AF3_FL_RBL=0 / 1`, trunk ms:

| | 522 tokens | 783 tokens |
|---|---|---|
| Boltz-2 | 2,124.3 -> 2,056.2 (-3.2%; fold 2,977 -> 2,905) | 4,966.4 -> 4,787.0 (-3.6%; fold 6,375 -> 6,184) |
| AlphaFold 3 | 1,328.9 -> 1,283.4 (-3.4%) | |
| OpenBind-0 | 1,332.3 -> 1,285.3 (-3.5%) | |
| RoseTTAFold3 | 1,418.5 -> 1,370.4 (-3.4%) | |
| Protenix-2 (gated form) | 2,737.9 -> 2,722.5 (-0.6%) | |
| OpenDDE (gated form) | 4,458.5 -> 4,420.6 (-0.9%) | |

Measured and not kept: two stages and 18 key tiles (1,152 tokens) - 783 tokens -1.6% where three stages give -3.6%, and
1,044 tokens +1.6% (119 blocks for 132 SMs there, and two stages starve the ring); the 64-wide gated heads at two rows a
block - Chai-1's trunk +1.9% at 522 tokens, IntelliFold-2's +1.3%. So the bias is ~3.5% of the kernel's fold share, not the
57% its bytes suggested: flash90K at length is bound by its products and arithmetic, as the RTX PRO 6000 agent's ablations of
flash8 also read. af3 and af2 gates pass unmoved (neither has a case past 512 tokens: the eight models above are the check).

**The H100 agent's persistent widening kernel (062a27e) on a GH200 (00:45 on 2026-12-13).** `LF_UPSW90_PERS=0 / 1`, protocol,
5CAJ + alignment, byte-identical throughout: Boltz-2's diffusion 401.7 -> 382.0 ms (fold 1,027 -> 1,007; the three-part
form `launchPers<192, 3>`), OpenDDE's fold 1,718 -> 1,710; IntelliFold-2, Chai-1 (two calls) and RoseTTAFold3 level; and
AlphaFold 3's two-part form `launchPers<128, 4>` 2 ms SLOWER (diffusion 338.4 -> 340.3, twice), so at 132 SMs `run` keeps
`launch<2, 128, 3, 2>` and only `run3` goes persistent. ESMFold2's sampler level. af3 and ef2 gates pass unmoved.

**What bounds flash90K: three experiments, none kept (01:25 on 2026-12-13).** Boltz-2, protocol, the kernel's share of the
trunk in brackets.
- *Ablation* (time only, a flag in the kernel's parameters; the flag's own branches cost the kernel ~20%, so read the
  ratios, not the times): 1,044 tokens - no value product -19% of the kernel, no score product -6%; 261 tokens -11% and -3%.
  The tensor pipe is a quarter of this kernel; an all-e4m3 value product (the RTX PRO 6000 agent's flash8 route) could
  return at most half of the 19%, before the cost of putting the probabilities in bytes. Not built.
- *The running maximum subtracted by the tensor pipe* (from the second tile S += (-max / 16) x ones[16 x 64], a k16 f16
  product on the score product's commit; the 16 subtractions a tile and thread go, 52 instructions -> 36): SLOWER - trunk
  580-585 -> 597 ms at 261 tokens, 2,054 -> 2,152 at 522, 9,300 -> 9,863 at 1,044 (+6%). One more product on the commit
  costs more than sixteen subtractions save: the tile's time is the wgmma issue-commit-wait chain, not instruction count.
- *Three blocks an SM for tok90K* (two stages; 396 seats for five samples' 400 items, one wave): AlphaFold 3's diffusion
  337.7 / 341.8 / 339.8 / 342.9 ms (off / on / off / on). With the two-query-tile form of 22:55, three trials now say the
  token attention at five samples is not waiting for seats.
So both attention kernels are bound by the latency of their product chain a tile (issue, commit, wait, then arithmetic that
cannot start earlier), which more blocks, fewer instructions and fewer delivered bytes (the resident bias: -3.5% of a
trunk) each move only a little. What is left is fewer tiles: wider key tiles a product (m64n128 scores, half the chain
links a key) - the one form not yet tried.

**The exponential's unit is not flash90K's bound either (01:24 on 2026-12-13; dev/probes/sfu.cu).** A probe of this card:
plain f16x2 arithmetic 3.2e13 instructions a second (2.5e11 an SM); `ex2.approx.f16x2` 2.2e12 (1.7e10 an SM, 14.6 plain
operations' time) and `ex2.approx.f32` 4.8e12 - so per score the packed form is no faster than the f32 one, and a call's
2.3e9 packed exponentials at 1,044 tokens would be 1.03 ms of its 1.26 if nothing else ran. In the kernel they are not:
- two key tiles a link of the product chain (both score products under one commit, one softmax step, both value products
  under one more): trunk 580-585 -> 610 ms at 261 tokens, 2,054 -> 2,189 at 522, 9,300 -> 9,233 at 1,044 (-0.7%, the
  four-stage streamed form only; the three-stage resident forms lose a stage they need);
- the exponential in ten plain operations (`ex2a`: round by 1545 - x, a cubic for 512 2^f, the exponent by an integer
  subtract; 6.5e-4 relative against 2^x in f16, exactly 0 for a masked key), Boltz-2's trunk over three passes at 1,044
  tokens: all on the special unit 2,545 ms (today's), half and half 2,598, all arithmetic 2,727, and NO exponentials at
  all (time only) 2,384.
So the exponentials are 6% of that trunk, 18% of the kernel, and the special unit runs beside the arithmetic, not instead
of it. The kernel's time by part at 1,044 tokens: exponentials 18%, value product 19%, bias delivery 10%, score product
6%, and the other half is key/value delivery, the max/subtract arithmetic and the stage barriers - no one bound, and each
part already at or near its own rate. flash90K is finished at this design; a larger step needs fewer scores, not faster ones.

**cuBLASLt's FAST_ACCUM on the FP8 products (the H100 agent's bcb4ec6, its tricontract.cuh half) on a GH200 (01:46).**
`LF_FP8_FA=0 / 1`, protocol, 5CAJ + alignment, trunk ms: Boltz-2 581.2 -> 569.2 at 261 tokens and 2,057.0 -> 2,025.1 at
522, ESMFold2.1 (21 passes) 592.6 -> 583.1, OpenDDE 1,064.0 -> 1,057.5, Chai-1 687.9 -> 683.3, AlphaFold 3 322.8 -> 320.6.
Its timed heuristic pick (`LF_FP8_PICK`) is level to slower here (Boltz-2 581 / 583, 2,057 / 2,069 at 522; ESMFold2-fast
at 512 682 / 688) and is off at 132 SMs. Ligand bonds, 5CAJ + alignment, twelve seeds, FA off / on: ESMFold2.1 + GOL
0.0204 / 0.0224 A (max 0.029 / 0.029 - the H100A agent's seed-3 outlier does not appear here), ESMFold2.1 + ATP 0.0457 /
0.0439 (max 0.061 / 0.049), Boltz-2 + ATP 0.0496 / 0.0486 (0.063 / 0.056), AlphaFold 3 + ATP 0.0501 / 0.0484 (0.064 /
0.054); pLDDT within 0.07. **Baselines re-recorded (af3, af2)**: every FP8 product's rounding changes, and six cases left
their bands - protenix2-6mrr 1.53 -> 0.655 A (its known two basins), openbind0-6mrr 1.724 -> 1.796 (pLDDT 83.50 -> 83.55),
opendde_v2-6mrr 1.852 -> 1.913 (the case that flips on any rounding change), af3-kitchen-sink pLDDT 83.24 -> 84.46 (ligand
0.048 -> 0.044), af3-glycan pLDDT 46.35 -> 47.09 and af2's 5caj-seq pLDDT 30.86 -> 31.44 (two poorly predicted cases).
None is worse in a way the ligand audits or pLDDT see. ef2 gate unmoved.

**The H100A agent's alternating pair buffers and single-track overlap for Chai-1 (1c27657) on a GH200 (01:54).** Chai-1 as
the other group runs it (11 passes, two calls a step, 5 samples), 5CAJ + alignment: trunk 754.7 -> 727-730 ms, fold 1,248
-> 1,224 (FAST_ACCUM is ~4 ms of that); at 522 tokens 3,804 (the 22:50 scorecard) -> 3,586. af3 gate unmoved. Its 8ddfc9f
(512-channel triangle outputs paired through shared memory) conflicts with this branch's tinw90.cuh and is not taken yet.

## The scorecard again at efdf927 (02:06 on 2026-12-13): 1.65x of 28175e1 over the other group's six, from 1.60x

Their protocol, 5CAJ homomers of one to five chains with alignments, whole fold, this branch against 28175e1 (the
baseline re-measured at 261 and 522 tokens: within 0.2% of the 22:15 figures, which serve for the three longer sizes):

| model | 261 | 522 | 783 | 1,044 | 1,305 | geomean | at a12084e (22:50) | their bar |
|---|---|---|---|---|---|---|---|---|
| Chai-1 (11 passes, two calls) | 2.07 | 2.19 | 2.29 | 2.26 | 2.23 | **2.21x** | 2.10x | 4.0x |
| ESMFold2 (ef2.1) | 1.95 | 1.86 | 1.89 | 1.86 | 1.87 | **1.89x** | 1.82x | 2.2x |
| OpenDDE | 1.57 | 1.58 | 1.56 | 1.53 | 1.51 | **1.55x** | 1.51x | 2.6x |
| Boltz-2 | 1.54 | 1.52 | 1.53 | 1.51 | 1.49 | **1.52x** | 1.47x | 2.6x |
| RoseTTAFold3 | 1.47 | 1.43 | 1.46 | 1.44 | 1.43 | **1.45x** | 1.42x | 2.9x |
| OpenBind-0 | 1.41 | 1.42 | 1.45 | 1.44 | 1.44 | **1.43x** | 1.40x | 2.6x |

This branch, ms, 261 / 522 / 783 / 1,044 / 1,305: Chai-1 1,224 / 3,593 / 7,885 / 14,461 / 23,344; ESMFold2 692 / 2,193 /
4,727 / 8,273 / 12,967; OpenDDE 1,700 / 5,898 / 14,036 / 26,958 / 44,926; Boltz-2 994 / 2,840 / 6,013 / 11,164 / 18,125;
RoseTTAFold3 464 / 1,613 / 3,725 / 7,372 / 12,280; OpenBind-0 691 / 1,993 / 4,247 / 8,023 / 13,054. What moved it since
22:50: the e4m3 grid-attention output, the resident bias to 832 tokens, FAST_ACCUM, the persistent three-part widening,
and the H100A agent's short tails, Chai-1 buffers and fused outer product.

**The H100 agent's Chai-1 commit (68124f5: FP8 grouped outer product, gin256K on m64n128k32) on a GH200 (03:02).** Chai-1 as
the other group runs it, 5CAJ + alignment, previous build -> this one, twice: trunk 722.1 / 725.5 -> 678.5 / 678.2 ms at
261 tokens (fold 1,217 -> 1,171), 2,599.9 -> 2,440.1 at 522 (fold 3,584 -> 3,422); IntelliFold-2 level. Ligand bonds, 5CAJ +
alignment + ATP, twelve seeds: Chai-1 0.0490 -> 0.0451 A (max 0.062 -> 0.059), pLDDT 93.19 -> 93.16; Protenix-2 unchanged to
the digit. (The A100 agent's caution applies: one input's seeds share a trunk, so this is one trunk sample; the gate's
other inputs are the rest of the evidence.) af3 and ef2 gates unmoved. Chai-1 is now 2.16x of 28175e1 at 261 tokens.

**Where the diffusion's time is at 261 tokens: 46% of it is fixed latency, not work (03:02).** AlphaFold 3's 200 steps by
sample count: 1 -> 193.8 ms, 2 -> 231.0, 3 -> 266.3, 5 -> 341.3, 10 -> 566.1: 157 ms + 37 ms a sample. The 157 ms is 0.78
ms a step that no sample pays for: ~200 launches a step at ~3.9 us each (the card's launch-to-launch floor is 1.45 us;
the rest is each kernel's first operand delivery and its epilogue). Batching already takes the marginal sample to 37 ms,
so running samples on separate streams cannot help (the A100 agent measured that slower too), and the persistent
denoiser kernel of 12-12 removed only the 1.2 us of the launch. What would move it is fewer stages a step, and every
stage but the attention is row-local - but a row-owning block must then read every weight (9 MB a block of the
transformer against 2 MB of activations), which is what made the fused forms lose. At five samples the diffusion is
1.20-1.33x of the baseline for this reason, and that is half of a 261-token fold.

**The H100 agent's a02e6ad (goutTrans90K edge tiles, the MSA's lane-order pack, the three-slot triOutG90K) on a GH200
(03:10).** Byte-identical. Protocol, 5CAJ + alignment, previous build -> this one, twice: Boltz-2's trunk 569.2 / 574.5 -> 558.2
/ 561.6 ms, Chai-1's (two calls) 677.8 / 678.1 -> 669.1 / 666.1, AlphaFold 3's 320.1 / 319.8 -> 319.9 / 320.0 (level),
ESMFold2.1's 559.7 / 559.0 -> 559.1 / 559.4 (level). Its tinw90.cuh part (the paired stores, measured level here at 01:5x)
is left out. af3 and ef2 gates unmoved.

🔴 **Correction to 0fa5d82 (03:12): its message says the af3 gate passed unmoved. It had not.** I committed and pushed before
reading the gate's verdict - the same mistake as d9aea89 on 12-12. One case moved with a02e6ad: af3-kitchen-sink (329
tokens, so the last key tile is 9 wide and goutTrans90K takes its new edge form), pLDDT 84.46 -> 83.79, ligand 0.044 ->
0.046, nucleic 0.034 unchanged. Checked after the fact: the same job on the previous and the new build at seeds 10, 42, 1
is 0.10 / 0.10 / 0.14 A apart, pLDDT 77.65 -> 78.90, 77.55 -> 78.81, 75.71 -> 76.24, ligand 0.050 / 0.050, 0.051 / 0.053,
0.051 / 0.052 - a rounding-order difference of the edge form (byte-identical at 261 tokens, not at 329), no defect.
**af3 baseline re-recorded** for that reason; the gate passes against it. The rule from now on is mechanical: the gate's
exit code is read before `git commit` runs, in the same command.

## The scorecard at 9c8a15b (03:45 on 2026-12-13): 1.68x of 28175e1 over the other group's six

Same protocol and inputs as 01:5x (this branch re-measured at five sizes; the baseline's figures of 22:15 / 01:5x reused):

| model | 261 | 522 | 783 | 1,044 | 1,305 | geomean | at efdf927 | their bar |
|---|---|---|---|---|---|---|---|---|
| Chai-1 (11 passes, two calls) | 2.19 | 2.31 | 2.45 | 2.38 | 2.35 | **2.33x** | 2.21x | 4.0x |
| ESMFold2 (ef2.1) | 2.00 | 1.96 | 1.99 | 1.94 | 1.93 | **1.96x** | 1.89x | 2.2x |
| OpenDDE | 1.57 | 1.57 | 1.56 | 1.53 | 1.51 | **1.55x** | 1.55x | 2.6x |
| Boltz-2 | 1.56 | 1.55 | 1.55 | 1.51 | 1.50 | **1.53x** | 1.52x | 2.6x |
| RoseTTAFold3 | 1.47 | 1.45 | 1.47 | 1.44 | 1.44 | **1.46x** | 1.45x | 2.9x |
| OpenBind-0 | 1.41 | 1.43 | 1.46 | 1.44 | 1.44 | **1.44x** | 1.43x | 2.6x |

This branch, ms, 261 / 522 / 783 / 1,044 / 1,305: Chai-1 1,157 / 3,408 / 7,377 / 13,728 / 22,161; ESMFold2 676 / 2,090 /
4,494 / 7,933 / 12,518; OpenDDE 1,701 / 5,915 / 14,039 / 26,954 / 44,894; Boltz-2 981 / 2,797 / 5,946 / 11,136 / 18,054;
RoseTTAFold3 464 / 1,588 / 3,701 / 7,363 / 12,259; OpenBind-0 688 / 1,982 / 4,230 / 8,026 / 13,035.

**The H100A agent's warning on goutTrans90K's edge form, checked here (03:47).** 5CAJ + alignment + GOL (267 tokens: the
edge form's length), twelve seeds, `AF3_GOUT_TRANS_EDGE=0 / 1`, ligand bonds: RoseTTAFold3 0.0904 / 0.0890 A (max 0.113 /
0.114; the H100A agent's card read a worst bond 0.115 -> 0.194), AlphaFold 3 0.0263 / 0.0264 (0.045 / 0.046), Boltz-2 0.0217
/ 0.0213 (0.030 / 0.033); pLDDT within 0.05. Level on this card: the form stays on.

**The H100A agent's tinw90.cuh as of 3b9c3bf (wide bf16 planes by TMA, grouped gate stores) on a GH200 (03:59): level, not
taken.** Whole file swapped in; protocol, 5CAJ + alignment, trunk, previous / this, twice: IntelliFold-2 1,581.4 / 1,587.0
-> 1,587.2 / 1,591.4 ms, OpenDDE 1,055.8 / 1,055.2 -> 1,064.1 / 1,057.7, OpenDDE-v2 1,518.4 / 1,521.9 -> 1,524.8 / 1,523.5;
outputs identical. Its 51-67 ms on an H100 PCIe are on the bf16 planes; this branch's wide models write e4m3 planes
(the default since tinw90RK), which that path does not touch.

## 🔴 The user's rule restated, and an audit of this branch against it (04:54 on 2026-12-13)

**"Make sure we are not cheating and changing settings nor skipping any calculations."** An experiment I had built minutes
before (AF3_DCACHE: the middle blocks of the denoiser's token transformer carried from one step to the next) IS skipping
calculations; it was removed unmeasured and never committed. No such form is to be built, opt-in or not. The audit:

1. **Settings.** `--help` of 28175e1 and of this branch differ only in main's own additions (Helico, a chain index for
   --modify, wording): every default is the same (3 recycles, 200 steps, 1 sample, --max-msa=1024, the sampler, no recycle
   tolerance). Under the protocol each model's own report of its work is identical on both builds - tokens, MSA rows read,
   "11 passes", "200 steps x 5" (RoseTTAFold3 50), ESMFold2 "1024 rows" and "134 steps" - for AlphaFold 3, Boltz-2,
   OpenBind-0, OpenDDE, RoseTTAFold3, Chai-1 and ESMFold2.1.
2. **Skipped work.** Every added line since 28175e1 that says skip / omit / bypass, read: padding rows and columns past the
   sequence (skipRows, the short key tiles), Chai-1's mask pass leaving rows whose mask is 1 untouched (byte-identical),
   atan(0) in the MSA embedding, and `converged()`, which returns false unless --recycle-tolerance is given. Nothing that
   a real token, row, pass, step, sample or block would have computed is left out.
3. **What IS different is the arithmetic's precision, and it is about half of the gain.** On this card 28175e1 runs
   16-bit operands only (its default and its `--no-fp8` are the same time and the same fold); this branch by default runs
   many products on 8-bit (e4m3) operands. 5CAJ + alignment, the other group's protocol, 261 tokens, ms and the ratio to
   28175e1; the last column is the same-seed CA RMSD from the float32 fold (`--exact`), 28175e1 / branch / branch --no-fp8:

| model | 28175e1 | branch (default, 8-bit forms) | branch --no-fp8 (16-bit only) | A from --exact |
|---|---|---|---|---|
| Chai-1 (11 passes, two calls) | 2,533.0 | 1,162.4 (2.18x) | 1,736.7 (1.46x) | 0.03 / 0.76 / 0.03 |
| ESMFold2.1 | 1,353.0 | 665.2 (2.03x) | 1,068.2 (1.27x) | 0.02 / 0.08 / 0.03 |
| OpenDDE | 2,673.6 | 1,700.7 (1.57x) | 2,190.4 (1.22x) | 0.02 / 0.20 / 0.02 |
| Boltz-2 | 1,530.8 | 983.8 (1.56x) | 1,266.0 (1.21x) | 0.02 / 0.40 / 0.25 |
| RoseTTAFold3 | 683.7 | 463.9 (1.47x) | 544.9 (1.25x) | |
| OpenBind-0 | 971.6 | 692.9 (1.40x) | 841.8 (1.15x) | |
| AlphaFold 3 | 942.7 | 687.1 (1.37x) | 810.7 (1.16x) | 0.02 / 0.03 / 0.02 |

   pLDDT, 28175e1 / branch / branch --no-fp8 / --exact: Chai-1 94.09 / 93.88 / 93.99 / 93.97; ESMFold2.1 92.11 / 92.07 / 92.12 /
   92.22; OpenDDE 96.39 / 96.32 / 96.41 / 96.29; Boltz-2 95.15 / 95.13 / 95.13 / 95.18; AlphaFold 3 95.38 / 95.41 / 95.38 / 95.39.
   (Boltz-2's 0.25 A with no 8-bit form is 16-bit rounding order: it moves that much on any such change.)
So: no setting changed, no calculation skipped; with the baseline's own precision this branch is 1.15-1.46x, and the rest
of each ratio is 8-bit operands - an approximation of the kind the goal allowed ("small ... if it holds"), audited for
ligand bonds form by form, but an approximation. Whether that counts is the user's to say; both columns are reported
from now on.

## 🔴 Chai-1 loses 5 pLDDT above 500 tokens on the 8-bit path, and what the other group said (05:26 on 2026-12-13)

**The other group's reply, relayed by the user.** Their bars use NO FP8 or int8 math - 16-bit formats or wider, with some
small numerical approximations that lower the precision of some values; an 8-bit version is being tested separately. They
skip calculations that are redundant or contribute effectively nothing, but run every recycle, diffusion step and sample,
and each model passes an accuracy test against stock. Computing the pair conditioning and the reference atom features once
(they do not depend on the coordinates) is exact, and they do it; reusing features that depend on the coordinates would
not be. (This port already computes those once: a step's launches are the token blocks and the atom blocks alone.)
So the like-for-like column for their 2.6-4x is this branch's `--no-fp8`: 1.15-1.46x. **The user: optimise with and
without the 8-bit forms** - both columns are targets now.

**Their bug report, reproduced here.** "Chai-1 on neon-opt-h100 loses 3-7 pLDDT on inputs above 500 tokens; --no-fp8 fixes
it." On this branch, 5CAJ homomers with alignments, their protocol (11 passes, two calls, 5 samples), pLDDT / ipTM:
| tokens | 28175e1 | this branch | this branch --no-fp8 |
|---|---|---|---|
| 261 | 94.09 | 93.88 | 93.99 |
| 522 | 91.15 / 0.306 | **86.33 / 0.088** | 90.56 / 0.137 |
| 783 | 90.44 / 0.292 | **85.14 / 0.120** | 89.62 / 0.152 |
main of 12-10 (1063c96) is 90.67 at 522 tokens (its default is 16-bit on this card). The other seven models and ESMFold2.1
at 522 tokens are within 0.3 pLDDT of 28175e1 (AlphaFold 3 88.63 / 88.41, Boltz-2 94.04 / 94.13, OpenBind-0 88.55 / 88.76,
OpenDDE 91.33 / 91.12, RoseTTAFold3 82.79 / 82.82, Protenix-2 90.81 / 90.74, IntelliFold-2 90.02 / 90.20, ESMFold2.1 90.33 /
90.06): it is Chai-1's alone. **Every accuracy audit I ran tonight was at 261-267 tokens, which is why none saw it.**
Not found by switches: each of twenty-eight 8-bit switches off alone, eight together, the Hopper kernels' two size floors,
and five unswitched triangle / transition sites off by a debug build all leave it at 85.7-86.2. A bisection by build
between 1063c96 and this branch is running. Until it is found, Chai-1's ratios above 500 tokens (2.3-2.45x) are NOT valid:
the valid figure is `--no-fp8`'s (522 tokens: 7,891 -> 5,161 ms, 1.53x).

## 🔴 Chai-1's loss above 500 tokens found and fixed: an 8-bit operand written at a fixed scale that clipped (07:08 on 2026-12-13)

**The bug is mine.** A bisection by build between main (1063c96, good) and this branch gave bd2a234 (12-11 20:02): the
denoiser transition's down projection as an FP8 GEMM, whose input - the gated activation silu(a) b, 1,536 wide - was
written e4m3 at a FIXED x4. e4m3 saturates at 448, so x4 clips at 112, and Chai-1's activations pass that from ~500
tokens (and a little at 261: 0.31 A from the f16 form there). `AF3_DOWN8=0` restored pLDDT; no other switch did. The H100
and H100A branches inherited it and found the same independently.
Chai-1, 1 sample, their protocol, against the f16 down projection at the same seed (pLDDT; CA RMSD from it):
| scale | 522 tokens | 783 tokens |
|---|---|---|
| f16 (AF3_DOWN8=0) | 90.61 | 89.65 |
| x4 (as shipped) | 85.68; 8.72 A | 84.74; 10.73 A |
| x2 | 86.98; 2.70 | 84.55; 6.33 |
| x1 | 90.62; 0.20 | 89.71; 0.55 |
| x0.5 | 90.66; 0.34 | 89.74; 0.38 |
| x0.25 (now the default) | 90.67; 0.19 | 89.75; 0.37 |
| x0.125 | 90.66; 0.20 | 89.74; 0.27 |
e4m3 is a floating format: the scale only moves where it under- and overflows, so a low scale costs nothing measurable
and the diffusion keeps its speed (345 ms at every scale; 372 with the f16 form). At x0.25 against the f16 form on eight
models at 261 tokens and four at 522: as close as x4 or closer everywhere.

**LF_E8_SAT=1: a probe that counts an 8-bit operand's bytes at the format's ceiling** (`e8Sat()` after the kernel that
writes it, counted on the device, reported a fold; af3/src/common.cuh; padding rows excluded). Sites: the denoiser's
AdaLN output, gated activation and attention output; the trunk's triangle planes (128 and 256 channels), pair
transition (LN and gated), grid attention output, outer product operands (plain and grouped), MSA averaging values and
output; ESMFold2's triangle planes, outer product operands and sampler operands. What it found beyond Chai-1, protocol
folds of 5CAJ and its homodimer (values at the ceiling a fold):
| site | scale it had | who clipped | now |
|---|---|---|---|
| denoiser AdaLN output | x16 (28) | Boltz-2: 26-29 a million | x4 (AF3_ADALN8_SC) |
| wide pair transition's gated activation | x2 (224) | OpenDDE 1,300-3,300, OpenDDE-v2 5,400-16,500, IntelliFold-2 7,500-14,400; still 70 at x0.5 | x0.25 (AF3_GLU90_HSC) |
| grid attention output | x8 (56) | Chai-1 41-65, OpenDDE-v2 120-162 | x2 (AF3_GRID_OUT8_SC) |
| outer product operands | x4 (112) | Protenix-2 27-50 | x1 (AF3_OPM8_SC) |
| ESMFold2.1's outer product operands | x8 (56) | 1,100-1,400 a MILLION at 261-783 residues | x1 (EF2_OPM8_SC) |
With the new scales: nothing at the ceiling at any site, ten models at 261 and 522 tokens and six at 783. (The fused
kernels that keep an e4m3 operand in shared memory or registers - the 256-channel transition, ESMFold2's pair kernels -
are not probed: the next thing to instrument.)
Accuracy after, pLDDT, their protocol, 28175e1 / this branch: Chai-1 94.09 / 93.99 at 261, 91.15 / 90.46 at 522, 90.44 /
89.61 at 783 (this branch's --no-fp8: 93.99 / 90.56 / 89.62 - the 8-bit path now equals the 16-bit one; main of 12-10 is
90.67 at 522, so the last half point to 28175e1 predates the 8-bit forms). The others at 522 / 783: AlphaFold 3 88.28 /
86.80, Boltz-2 94.22 / 93.26, RoseTTAFold3 82.81 / 82.58, Protenix-2 90.70 / 88.29, OpenDDE 91.1 / 89.15.
Ligand bonds, 5CAJ + alignment + ATP, twelve seeds, 9c8a15b / now: Chai-1 0.0451 / 0.0457 A, Boltz-2 0.0486 / 0.0492,
OpenDDE 0.0523 / 0.0501, IntelliFold-2 0.0590 / 0.0583, Protenix-2 0.0485 / 0.0492, AlphaFold 3 0.0484 / 0.0486; the
kitchen-sink job over eight seeds 0.0505 / 0.0514, pLDDT within 0.6 a seed; ESMFold2.1 ATP 0.0435 / 0.0442, GOL 0.0285 /
0.0207. **af3 baseline re-recorded**: the denoiser's and the outer product's operands round differently at the new scales
and two cases left their bands - af3-kitchen-sink pLDDT 83.79 -> 85.15 (ligand 0.046 -> 0.051; that seed has flipped
between 83 and 85 with every rounding change tonight) and af3-glycan 47.09 -> 45.52 (a poorly predicted case). ef2 and
af2 gates unmoved.
**The lesson, for every agent: a fixed scale on an 8-bit operand is a claim about every input's range.** Audit at 500+
tokens, count saturation, and leave a factor of four.

## The path WITHOUT the 8-bit forms is a target of its own: tin90K's bf16-plane form (07:08)

The other group's bars use no 8-bit math, so `--no-fp8` is the like-for-like column and the user asked for both to be
optimised. On that path this card's 128-channel triangle multiplication fell back to triIn256K (9% of a 261-token
AlphaFold 3 fold). `tin90::run16`: tin90K with bf16 planes (a 64-channel block of a and b is a whole 16 KB stage: the
first block staged in the tile's own stage, the second in 16 KB a warpgroup of its own), both directions in the outgoing
layout, the bf16 contraction, tout90's gated output. Protocol, 5CAJ + alignment, --no-fp8, TIN90_P16=0 / 1, fold ms
(the bisection was building beside these: read the ratios): AlphaFold 3 810.5 -> 785.8 at 261 tokens (trunk 380.6 ->
356.1) and 2,319 -> 2,241 at 522; Boltz-2 1,262 -> 1,230 and 3,541 -> 3,434; OpenBind-0 839 -> 815; RoseTTAFold3 545 ->
520. The same seed 0.01-0.08 A, pLDDT within 0.07. (A first version wrote the incoming direction in its natural layout
and the contraction summed the planes' never-run padding rows: NaN. The outgoing layout for both sums over the
contiguous index alone.)
**Not kept: gin90K's products on e4m3 operands** (dev/probes/gin90-x8.patch.txt): trunk -1.3% at 522 tokens, -1.4% at 783,
for AlphaFold 3 -0.08 pLDDT at both and Boltz-2 1.1-1.4 A from its fold.

## The H100 agents' trees taken whole, with this card's rules and this branch's fixes on top (08:10 on 2026-12-13)

The branches had drifted apart by cherry-picks (a three-way merge by file: ~150 conflicts), so the Hopper kernel sources
were taken as the H100 branch has them at 5a6d5e6 (which holds the H100A agent's work to 06:5x) and re-fitted: this branch's
62bbeb0 (the scales, `e8Sat()`, `tin90::run16`) applied on top - their Chai-1-only x1/4 becomes `down8Scale()` for every
model - and four rules for 132 SMs kept: `upsw90::run` not persistent, cuBLASLt's timed pick off, the wide models' e4m3
planes by default, and ESMFold2's FP8 output projection from 256 residues (their rule names 114 SMs alone, which left
this card on the 16-bit projection: 682 against 663 ms). Protocol folds, 5CAJ + alignment, 62bbeb0 -> this, ms:
| | 261 default | 261 --no-fp8 | 522 default | 522 --no-fp8 |
|---|---|---|---|---|
| Chai-1 (11 passes, two calls) | 1,164.9 -> 1,140.8 | 1,740.4 -> 1,711.6 | 3,405.8 -> 3,364.7 | 5,138.1 -> 5,074.5 |
| Protenix-2 | 1,080.5 -> 1,061.9 | 1,587.0 -> 1,570.6 | | |
| IntelliFold-2 | 2,015.3 -> 1,996 | 2,656.2 -> 2,634.7 | | |
| RoseTTAFold3 | 463.9 -> 463.9 | 520.0 -> 513.3 | 1,593.3 -> 1,585.9 | 1,768.2 -> 1,750.0 |
| AlphaFold 3 / Boltz-2 / OpenDDE / OpenBind-0 | level | level | level | level |
(What they are: the H100 agent's noResidual atom kernels and Chai-1 compact q/k/v, the H100A agent's skipped last MSA
update - its output is read by nothing - and bf16 triangle kernels for the 16-bit path.) Outputs: pLDDT unchanged to
0.04 on every model at both sizes; nothing at e4m3's ceiling (LF_E8_SAT, ten models, 261 and 522 tokens); ATP bonds over
twelve seeds Chai-1 0.0457 -> 0.0463 A, Protenix-2 0.0492 -> 0.0492, IntelliFold-2 0.0583 -> 0.0583, RoseTTAFold3 0.0528.
af3 and af2 gates unmoved.

## The scorecard in both columns at 40ed605 (08:32 on 2026-12-13): 1.71x with the 8-bit forms, 1.30x without

The other group's protocol, 5CAJ homomers of one to five chains with alignments, whole fold against 28175e1 (whose
default is 16-bit on this card); the ratio at 261 / 522 / 783 / 1,044 / 1,305 tokens and its geometric mean:

| model | default (8-bit forms) | geomean | --no-fp8 (16-bit only) | geomean | their bar (no 8-bit math) |
|---|---|---|---|---|---|
| Chai-1 (11 passes, two calls) | 2.22 / 2.35 / 2.48 / 2.40 / 2.37 | **2.36x** | 1.48 / 1.55 / 1.63 / 1.64 / 1.63 | **1.59x** | 4.0x |
| ESMFold2 (ef2.1) | 2.13 / 2.09 / 2.12 / 2.03 / 2.04 | **2.08x** | 1.27 / 1.20 / 1.17 / 1.16 / 1.16 | **1.19x** | 2.2x |
| OpenDDE | 1.57 / 1.57 / 1.56 / 1.53 / 1.51 | **1.55x** | 1.21 / 1.24 / 1.24 / 1.25 / 1.24 | **1.24x** | 2.6x |
| Boltz-2 | 1.56 / 1.55 / 1.56 / 1.52 / 1.50 | **1.54x** | 1.25 / 1.26 / 1.26 / 1.28 / 1.26 | **1.26x** | 2.6x |
| RoseTTAFold3 | 1.49 / 1.46 / 1.48 / 1.44 / 1.44 | **1.46x** | 1.33 / 1.32 / 1.30 / 1.32 / 1.30 | **1.31x** | 2.9x |
| OpenBind-0 | 1.42 / 1.43 / 1.46 / 1.45 / 1.45 | **1.44x** | 1.20 / 1.24 / 1.26 / 1.30 / 1.28 | **1.26x** | 2.6x |

pLDDT, default / --no-fp8, at 261, 522, 783, 1,044, 1,305: Chai-1 94.00 / 93.99, 90.50 / 90.56, 89.56 / 89.61, 89.20 / 89.34,
88.49 / 88.64; ESMFold2 91.99 / 92.15, 90.05 / 90.31, 88.35 / 88.63, 87.48 / 87.58, 86.96 / 87.12; OpenDDE 96.30 / 96.41,
91.10 / 91.27, 89.15 / 89.53, 88.27 / 88.60, 87.59 / 88.12; Boltz-2 95.10 / 95.15, 94.22 / 94.01, 93.26 / 92.97, 93.29 / 93.78,
92.74 / 92.56; RoseTTAFold3 87.52 / 87.61, 82.84 / 82.81, 82.58 / 82.57, 82.42 / 82.42, 82.25 / 82.24; OpenBind-0 92.12 / 91.87,
88.64 / 88.56, 86.65 / 86.65, 86.13 / 85.85, 84.89 / 85.28. The 8-bit forms cost ESMFold2 0.1-0.3 and OpenDDE 0.1-0.5 (it
grows with length: the next accuracy item); the rest are within their seed noise.

## The 16-bit column made honest, and the H100 agent's 16-bit fused widening (482dcfd) (09:13 on 2026-12-13)

**🔴 My --no-fp8 figures for the wide models were not 16-bit.** `tinw90::enabled()` asked `hopperKernels()`, not
`fp8TriHopper()`, so under --no-fp8 the 384- and 512-channel triangle input still multiplied an e4m3 plane by e4m3 weights
(tinw90RK, 9% of OpenDDE's fold there); and 482dcfd's own fix does the same for the wide triangle OUTPUT (toutw90) and the
denoiser's dgemm90. With both, `LF_E8_SAT=1 --no-fp8` reaches no 8-bit operand on any model and the profile holds no e4m3
kernel. The honest 16-bit column at 261 tokens, protocol folds against 28175e1: OpenDDE 2,669.7 -> 2,417.6 ms (**1.10x**,
where I had reported 1.21x), IntelliFold-2 3,351.7 -> 3,045.1 (**1.10x**, not 1.26x), OpenDDE-v2 3,298.6 ms. The other
models' 16-bit paths never took those kernels.
**482dcfd's 16-bit fused widening + SwiGLU (upSwigluF16Pers1K)**, --no-fp8, 261 tokens, 40ed605 -> this, fold ms: AlphaFold
3 784.5 -> 771.0 (diffusion 401.6 -> 388.4), Boltz-2 1,228.8 -> 1,201.3, OpenBind-0 812.2 -> 774.4, Protenix-2 1,570.3 ->
1,533.5, ESMFold2.1 1,070.5 -> 1,063.1; Chai-1 level, RoseTTAFold3 +1.5 ms. The default column level on all nine.
**The wide triangle input's plane clipped too** (the probe's new site, tinw90.x8): the LayerNorm'd plane was written e4m3
at x16 (28) and 214-249 values a million sat at the ceiling for OpenDDE at 261-783 tokens, ~30 for IntelliFold-2 and
OpenDDE-v2. Now x4 (`tinw90::XSC`): none. It is NOT what costs OpenDDE its 0.1-0.5 pLDDT on the 8-bit path - protocol
pLDDT x16 / x4: 96.30 / 96.30, 91.10 / 90.87, 89.15 / 89.10 at 261 / 522 / 783 tokens (--no-fp8 96.41 / 91.27 / 89.53) -
that is the forms' own 3-bit mantissa (glu90Fp8's -0.17 was measured on 12-12). ATP bonds over twelve seeds, x16 / x4:
OpenDDE 0.0501 / 0.0504 A, IntelliFold-2 0.0583 / 0.0488 (its seed-4 outlier of 0.164 gone), OpenDDE-v2 0.0539 / 0.0605
(a seed at 0.146 where x16 had one at 0.083): an outlier a dozen seeds either way on these models, the means level.
af3, ef2 and af2 gates pass unmoved.

**The H100A agent's 16-bit grid attention with its bias resident and a short last tile (9f03227) at 132 SMs (09:35).**
Applied by hand over this tree's flash90.cuh (it uses the layout's BT parameter: ten bias tiles for a single query
buffer); its 114-SM rule opened to 132 (`FL90_F16RB=0 / 1`). Byte-identical. Protocol, --no-fp8, off / on, fold ms: AlphaFold
3 770.8 -> 762.7 at 261 tokens and 2,221.8 -> 2,174.0 at 522 (-2.2%); Boltz-2 1,200.0 -> 1,193.5 and 3,393.5 -> 3,359.5;
OpenBind-0 776.1 -> 766.4; RoseTTAFold3 513.7 -> 507.7; Protenix-2 1,531.6 -> 1,498.8 (-2.1%); Chai-1 1,705.6 -> 1,700.5.
The default column does not take the kernel. af3 and af2 gates unmoved.

## tok90K against its bounds, by ablation: it is the TMA's aggregate bandwidth (09:49 on 2026-12-13)

The denoiser's token attention is 10% of an AlphaFold 3 fold (4,800 calls of 14 us at five samples) and by its
arithmetic should be ~2 us. Time-only ablations compiled into test_tok90 (dev/probes/tok90-ablation-f5.patch.txt), 261
tokens, us a call at 1 / 3 / 5 samples (80 / 240 / 400 one-tile items for 264 seats):
| | 1 | 3 | 5 |
|---|---|---|---|
| as shipped | 6.3 | 9.5 | 14.8 |
| no P V product / no Q K product / neither | 6.0 / 6.1 / 5.8 | 9.1 / 9.0 / 8.7 | 14.0 / 13.9 / 13.2 |
| no exponentials | 6.6 | 9.7 | 15.2 |
| no products, no exponentials | 5.3 | 9.2 | 12.9 |
| no bias load / no 16-channel K, V loads / neither | 6.2 / 6.3 / 6.2 | 8.1 / 8.5 / 7.5 | 13.3 / 13.6 / 12.6 |
| nothing but two loads a tile, five tiles | 4.6 | 5.5 | 8.1 |
| ...and one key tile in place of five | 3.0 | 3.4 | 4.1 |
| no output stores / no tanh in the gate | 6.1 / 6.3 | 9.2 / 9.4 | 14.3 / 15.3 |
- The arithmetic - both products and the softmax - is 1.9 us of 14.8. The exponential's unit is nothing here.
- **The bytes are the bound.** An item pulls five stages of 20 KB (bias 8, K 6, V 6) and 12 KB of queries and gate: 400
  items are 44.8 MB a call, and 264 blocks pulling at once get the card's 12.3 TB/s of TMA from L2 between them: 3.6 us
  if nothing waited. With four stages a five-tile item is two round trips, and a round of 264 x 80 KB is 1.7 us.
  Floor as built: launch 1.45 + ~3.6 of delivery + ~1.9 of arithmetic = ~7 us; it is at 2.1x of that.
- **Tried and not kept: five stages (F5)** - every tile of an item in flight, the gate read by plain loads to make
  the room, one query slot: correct (6.5e-4 from the reference, as shipped) and SLOWER, 14.6 -> 18.3 us at five samples,
  12.0 -> 13.9 at 200 tokens where the fifth stage is idle: a warp stalls on a plain load from memory where a TMA load
  into shared memory rode beside the tiles. There is no room for the gate AND a fifth stage at two blocks an SM.
- What is left is fewer bytes: the bias tile is 40% of a stage and is the same for the five samples of a (head, query
  tile). A block of R samples sharing it is 13.6-16 KB an item-tile for 20, but 80 such groups fill 80 of 132 SMs, and
  80 SMs' TMA is no more than 264 blocks' share of the card's - by the arithmetic it is level. Not built.

**The H100 agent's 4b9c479 (lane-ordered grid weights, wider bf16 triangle input, Chai-1's bf16 residual by TMA) on a
GH200 (10:04).** Merged over this tree with its scales and 132-SM rules kept. Byte-identical in both columns. Protocol, 5CAJ +
alignment, f300661 -> this, fold ms: Chai-1 default 1,144.9 -> 1,135.1 at 261 tokens and 3,360.7 -> 3,336.3 at 522;
Protenix-2 default 1,061.0 -> 1,053.0; OpenDDE default 1,702.5 -> 1,697.0 and 5,901.9 -> 5,873.7; ESMFold2.1 --no-fp8
1,059.2 -> 1,046.3 / 3,385.5 -> 3,344.4 / 7,599.9 -> 7,505.9 at 261 / 522 / 783 residues (-1.2%); the rest level.

## The scorecard in both columns at ecf53d2 (10:28 on 2026-12-13): 1.71x with the 8-bit forms, 1.29x on an honest 16-bit path

Same protocol, inputs and baseline as 08:5x; --no-fp8 now reaches no 8-bit operand on any model.

| model | default (8-bit forms), 261 / 522 / 783 / 1,044 / 1,305 | geomean | --no-fp8 (16-bit only) | geomean | their bar |
|---|---|---|---|---|---|
| Chai-1 (11 passes, two calls) | 2.22 / 2.36 / 2.50 / 2.41 / 2.39 | **2.38x** | 1.49 / 1.56 / 1.64 / 1.65 / 1.64 | **1.59x** | 4.0x |
| ESMFold2 (ef2.1) | 2.13 / 2.10 / 2.15 / 2.03 / 2.06 | **2.09x** | 1.29 / 1.22 / 1.19 / 1.17 / 1.17 | **1.21x** | 2.2x |
| OpenDDE | 1.57 / 1.58 / 1.56 / 1.54 / 1.51 | **1.55x** | 1.13 / 1.12 / 1.10 / 1.12 / 1.11 | **1.11x** | 2.6x |
| Boltz-2 | 1.56 / 1.55 / 1.56 / 1.52 / 1.50 | **1.54x** | 1.28 / 1.29 / 1.27 / 1.29 / 1.27 | **1.28x** | 2.6x |
| RoseTTAFold3 | 1.49 / 1.46 / 1.48 / 1.44 / 1.44 | **1.46x** | 1.35 / 1.36 / 1.30 / 1.32 / 1.30 | **1.32x** | 2.9x |
| OpenBind-0 | 1.41 / 1.43 / 1.46 / 1.45 / 1.45 | **1.44x** | 1.27 / 1.28 / 1.27 / 1.30 / 1.29 | **1.28x** | 2.6x |

🔴 **OpenDDE's 8-bit path falls away from its 16-bit one with length**: pLDDT default / --no-fp8 96.30 / 96.39 at 261 tokens,
90.87 / 91.34 at 522, 89.10 / 89.56 at 783, 88.20 / 89.21 at 1,044, 87.13 / 88.42 at 1,305. ESMFold2's stays 0.1-0.3. Chai-1's
signature was the same shape; being bisected by switch at 1,044 tokens.

## OpenDDE's loss at length on the 8-bit path: the wide transition's gated activation in three bits (11:49 on 2026-12-13)

The scorecard's pLDDT column showed OpenDDE's 8-bit path falling away from its 16-bit one with length. Measured by the
mean pLDDT of all ten samples of a protocol run (two folds of five; the best-ranked sample's alone moves +-0.3 at these
lengths), 5CAJ homomers with alignments:
| OpenDDE | 261 | 522 | 783 | 1,044 |
|---|---|---|---|---|
| all 16-bit (--no-fp8) | 96.38 | 91.45 | 89.53 | 89.03 |
| 8-bit path as it was (ecf53d2) | 96.30 | 91.00 | 89.00 | 88.10 |
| ...the wide transition 16-bit (AF3_GLU90_FP8=0) | 96.38 | 91.32 | 89.39 | 88.54 |
| ...the wide triangle input 16-bit (AF3_TINW90=0) | 96.27 | 91.13 | 89.33 | 88.36 |
| ...both | 96.35 | 91.38 | 89.66 | 88.88 |
| **now** | 96.36 | 91.29 | 89.47 | 88.57 |
IntelliFold-2 (93.73 / 93.74 at 261, 89.52 / 89.63 at 522, 86.01 / 86.10 at 783, default / 16-bit) and OpenDDE-v2 (88.34 /
88.27, 86.76 / 86.65) show nothing: it is OpenDDE's alone.
- **Not clipping, and not the scales**: nothing at the ceiling at any probed site; the transition at x2 or x0.25 is the same
  pLDDT; its e4m3 weights sit in the normal range (a third are exact zeros in the checkpoint itself).
- **The mechanism: a heavy tail in three bits.** OpenDDE's gated activation (silu(a) b, the down projection's operand)
  reaches past 896. e4m3 keeps three bits of mantissa: a value of hundreds carries an absolute error of tens into every
  output it feeds. `AF3_GLU90_DOWN8=0` - the widening still FP8, the gated activation bf16 and cuBLAS's bf16 down
  projection - gives back the whole of the transition's loss (783 tokens: 89.42 against 89.39 with the transition all
  16-bit) for 3.5% of the trunk where the all-16-bit transition costs 12%. **Now the rule at 384 channels**
  (`glu90::down8On(C)`). Cost: OpenDDE's fold +2.3% at 261 tokens (1,694 -> 1,733 ms), +2.0% at 522, +3.1% at 783, +3.0%
  at 1,044 - its default ratio 1.55x -> ~1.51x.
- **The probe's other end** (`e8low`: values below e4m3's smallest normal, and zeros): tinw90's a and b planes, written
  unscaled, had 23% of OpenDDE's values below 2^-6 and a third exact zeros. At x4 (`tinw90::planeScale()`, the
  contraction dividing by 16) 12%, none at the ceiling; pLDDT at 783 tokens 89.00 -> 89.09 (x16: 89.13 with 40 values a
  million clipped; x64: 88.80). The rest of that kernel's 0.1-0.3 is its e4m3 input plane and weights.
- What remains: 0.46 at 1,044 tokens, from tinw90 (16-bit there is +20% of the trunk). Left, and recorded.
ATP bonds over twelve seeds, before / after: OpenDDE 0.0504 / 0.0509 A (pLDDT 94.12 / 94.27), IntelliFold-2 0.0488 / 0.0488.
**af3 baseline re-recorded**: opendde_v2-6mrr, the bistable case (1.892 <-> 1.731 A, pLDDT 86.86 / 86.85), flipped with the
planes' new scale.

**tok90K at four blocks an SM, one item a block (the H100A agent's e5ff1fe) - and its e4m3-output launch, this branch's
(12:10 on 2026-12-13).** e5ff1fe's single-item form puts the output where the queries were (they are in registers by then),
so four blocks of two stages fit an SM and five samples of 193-384 tokens are one wave; three blocks of three stages
at 513-576. It was launched for the f16 output only: with the e4m3 output asked for (the default path) the same launch
wrote f16 into bytes read as e4m3 - forced on here it read 2% "faster" at pLDDT 56. The kernel's own E8 epilogue under
the single-item grid is the fix. Byte-identical in both columns; `TOK90_MB4=0 / 2`, protocol folds, diffusion / fold ms:
| | 261 default | 261 --no-fp8 | 522 default | 522 --no-fp8 |
|---|---|---|---|---|
| AlphaFold 3 | 339.3 / 684.9 -> 331.1 / 677.3 | 387.1 / 762.8 -> 379.4 / 756.7 | 636.1 / 1,971 -> 600.3 / 1,931 | 728.3 / 2,168 -> 690.1 / 2,131 |
| Boltz-2 | 383.5 / 980.8 -> 374.8 / 972.9 | 439.0 / 1,197 -> 432.9 / 1,188 | 695.9 / 2,791 -> 660.0 / 2,760 | 809.5 / 3,360 -> 773.5 / 3,322 |
| Chai-1 (two calls) | 461.4 / 1,133 -> 455.1 / 1,129 | 544.3 / 1,697 -> 539.9 / 1,692 | 853.2 / 3,334 -> 833.1 / 3,315 | 968.3 / 5,018 -> 949.5 / 5,003 |
OpenBind-0 343.4 / 691.7 -> 332.6 / 680.6 and Protenix-2 353.1 / 1,052 -> 346.2 / 1,044 at 261 tokens; 200 tokens -1.8%; 128
tokens and OpenDDE (ten rows a step) do not take it. This is the one-wave form my three-block trials of 12-12 and 00:5x
missed: they kept the output staging and so had two stages for three blocks, where this has two for four.

**flash90K in a one-kernel harness, and two pipelined forms of its step that lost (GH200, 2026-12-13 afternoon).**
`dev/kbench/af3_flashgrid.cu` runs the 128-channel models' grid attention alone on a real call's operands (Boltz-2, 522
tokens: `LF_DUMP_DIR`, sites `flg.*` in pairtrack.cuh; a pass being captured into a graph cannot be dumped, so
`LF_DUMP_CALL` must fall in the eager pass) and gives the fold's output (551 of 34.9 M values differ, none by more than
0.002). 343 us a call, 1.66e12 scores a second. In the whole fold's profile flash90K is 20.7% of Boltz-2 at 522 tokens
(563 of 2,720 ms; gin90K 6.9%, goutTrans90K 8.9%, goutg90K 2.0%). Built without one part at a time (`KB_ABL`): no
exponential 245 us (-28%); no score product 322 (-6%); no value product AND no exponential (the weights are then dead) 215
(-37%, so the value product is ~9%); no row-sum product 336 (-1.6%). Its own clock a phase (`KB_ABL=9`, which costs 10%):
running maximum + exponential 43.5%, value product 17.3%, bias rows + score product 16.8%, wait for the key/value tile
13.9%, an item's end 6.6%, its start 1.9%. On these operands only 0.7% of warp-steps (16 queries x a key tile) have every
weight flush to zero and 6.8% sit 8 bits under the running maximum (`KB_ABL=8`): the attention is diffuse, so no exact
skip of dead tiles exists. Two structural forms of the step, three rounds (`FL90_PIPE`, off):
1. the value product left in flight through the next tile's bias load and score product (two register banks, the stage
   released a step later): 343 -> 408 us; with the stage released at once (wrong output, timing only) 402; 90 registers,
   no spills - so neither the late release nor register pressure;
2. the next tile's score product issued before this tile's softmax, this tile's value product in flight through the next
   tile's softmax (three banks, `wait_group 1`): 537 us.
Both reproduce the fold's output. The tensor products are 6% + 9% + 1.6% of the kernel - there is nothing worth hiding
behind the softmax, and more commit groups in flight cost more than the waits they remove. This agrees with the 01:24
note above: the kernel is its softmax arithmetic plus tile delivery, each near its own rate.

**The H100 agent's 0c6a303 here (GH200, 2026-12-13 evening): packed softmax maxima in every flash90K / tok90K and the
exponential issued a 16-key group at a time with its value product behind it.** Byte-identical on five models at 261 and
522 tokens in both columns. Whole fold at 522 tokens, default / --no-fp8: Boltz-2 -1.0% / -1.0%, OpenDDE -1.7% / -0.6%,
RoseTTAFold3 -1.3% / -1.1%, OpenBind-0 -0.9% / -0.8%, Chai-1 -0.6% / -1.1%; at 261 tokens 0.1-1.0%. Kept. (So an overlap
of the exponential with tensor work does pay when it is WITHIN a tile's softmax - four commits of 16 keys - where this
branch's two forms across tiles lost; those experiments are out of flash90.cuh again, their numbers above.) Its
gridOut8Sc of 4 / 8 is not taken: this card's probe found x8 at the ceiling, and 2 stays.

**Standing and checks at 191fff5 (GH200, 2026-12-13 evening).** Scorecard, 261 / 522 / 783 / 1,044 / 1,305 tokens against
28175e1, protocol settings, default | --no-fp8: Chai-1 2.27 / 2.50 / 2.63 / 2.55 / 2.65 = **2.51x** | **1.67x**; ESMFold2
(five samples against 28175e1's one) **1.93x** | **1.17x**; OpenDDE **1.53x** | **1.13x**; Boltz-2 **1.58x** | **1.31x**;
RoseTTAFold3 **1.51x** | **1.35x**; OpenBind-0 **1.49x** | **1.31x**; six-model geomean **1.73x | 1.31x** (1.68 | 1.29 at
49bd741). `LF_E8_SAT=1` on all six at 261 and 522 tokens: no activation at the ceiling on the default path and no 8-bit
site at all under --no-fp8; the one flagged site is OpenDDE's wide-transition W1 WEIGHTS (44 of 677 M bytes at the top
code: a tensor's largest weights under its one scale, the same before the merge). `dev/seedspread.py` against MAIN's build
(4 seeds x 5 samples): at 261 tokens Chai-1, Boltz-2, OpenDDE, RoseTTAFold3 and OpenBind-0 all pass, mean pLDDT +0.01 /
+0.01 / -0.05 / -0.06 / +0.08; at 522 Chai-1 --no-fp8 passes (-0.01) and Boltz-2 default passes (-0.11); the 522-token
default results of this afternoon (Chai-1 -0.07, OpenDDE -0.16, RF3 0.00, OB-0 -0.03) stand, those outputs being byte-identical.

**Four rows a block on one streamed bias tile above 832 tokens - three rounds, dropped (GH200, 2026-12-13 night).** The
H100A agent's 82bbbee (four rows x one query tile, the streamed bias tile shared by the four rows; with its joined value /
row-sum product and trimmed tails it saves ~3% of a fold at 1,044 tokens on 114 SMs) does not apply to this branch's
flash90.cuh, so the launch form alone was built on this kernel's plain step: `flash90K<4, NST, half, 1, 32, K8, one query
tile, Q8, streamed bias>` for 833-1,400 tokens. Byte-identical every time; trunk ms at 1,044 / 1,305 tokens against the
two-row, two-query-tile form this card runs there:
| | Boltz-2 | AlphaFold 3 |
|---|---|---|
| two rows x two query tiles, four stages (kept) | 8,757 / 14,620 | 6,074 / 10,280 |
| four rows x one query tile, five stages | 8,845 / 14,800 | 6,134 / 10,389 |
| ... four stages | 8,861 / 14,846 | 6,130 / 10,411 |
| ... three stages | 8,813 / 14,826 | 6,106 / 10,399 |
So 0.5-1.5% slower at every stage count: at 132 SMs the two-query-tile form already amortises a key/value stage over two
query tiles, and halving the bias traffic does not pay for doubling the key/value tiles a block walks. What H100A gains is
most likely its joined product and its tails, which need its kernel; to be taken through the H100 branch when it lands there.

**goutTrans90K in a harness (GH200, 2026-12-13 night; this agent's stage under "all in on AF3").** `dev/kbench/af3_gouttrans.cu`
calls `gout90::runGateTrans` on a real Boltz-2 call's operands at 522 tokens (sites `got.*`): the fold's pair to the byte,
**278 us a call, 450 TFLOPS of 16-bit tensor work - 46% of the card's f16 rate** (its products are f16 in BOTH columns:
gate 128 -> 128, output 128 -> 128, W1 128 -> 1,024, W2 512 -> 128; the transition is 86% of them). It is 8.9% of a Boltz-2
fold at 522 tokens (788 calls) and 2.9x its arithmetic bound in the 261-token table above. Two ways down, in order:
1. its own clock a phase (as ESMFold2's triOutTrans90K got: there the transition steps reached 80% of the pipe and the
   LayerNorms were 21%) - what is this kernel's 54%?
2. an e4m3 transition in the default column (ESMFold2's fused kernel runs ~1,030 TFLOPS on e4m3 where this one runs 450 on
   f16): worth ~4% of a 128-channel fold at 522 tokens if it reached that - but an all-e4m3 pair transition was the form
   furthest from the f16 trunk on the Ada / Blackwell cards (the table near the top of this file), so it goes through
   dev/seedspread.py at 261, 522 and 783 tokens and the ligand audit before it is kept.
The card is power-capped through a fold (OPUS's check, repeated here), so a form that only overlaps work is not expected to pay.

**The 128-channel pair transition's products in e4m3 - goutTrans90K's E8 (GH200, 2026-12-13 night; idea 3 of
dev/ideas-gh200.md). KEPT for the default column.** The fused column-attention output + transition kernel's own clock a
phase (`KB_ABL=9`, f16 form, 278 us a call at 522 tokens): the transition 63.9%, LayerNorm of the pair + gate product 9.7%,
attention rows + output product 9.0%, residual + second LayerNorm 9.8%, residual + store 4.9%, the pair tile's wait 2.6%.
Three rounds:
1. e4m3 operands at the f16 form's step (64 hidden a step): the LayerNormed pair at x16 and the gated activation at x4 as
   e4m3 REGISTER fragments (four k a register - the weights' k axis packed in the fragment's order, `packE8K`), W1 / W2
   e4m3 at one power-of-two scale a tensor: 278 -> 243 us.
2. two hidden slices a step (m64n128k32 chains, 128 hidden into W2, every weight stage a full 16 KB): four steps a tile
   where the f16 form takes eight: **221 us (-20%)**; with it on the transition is 57.7% of the kernel.
3. the two register operands counted at e4m3's ceiling inside the kernel on a real Boltz-2 call (`KB_ABL=8`; LF_E8_SAT's
   scan cannot see registers): 0 of 35 M and 0 of 141 M bytes.
Against the f16 form on the same operands the pair after the kernel differs by 2.3e-3 relative rms. Whole fold, off -> on,
five samples: Boltz-2 -2.1% at 261 tokens and -2.7% at 522, AlphaFold 3 -1.4 / -2.3%, OpenBind-0 -1.1 / -2.3%,
RoseTTAFold3 -2.6 / -2.7%. Scorecard (261-1,305 tokens against 28175e1, default column): **Boltz-2 1.58 -> 1.61x,
RoseTTAFold3 1.51 -> 1.54x, OpenBind-0 1.49 -> 1.51x**; six-model geomean 1.74x | 1.31x. `--no-fp8` is untouched.
Accuracy: `dev/seedspread.py` against main (4 seeds x 5 samples) passes for Boltz-2, AlphaFold 3, OpenBind-0 and
RoseTTAFold3 at 261 and 522 tokens and Boltz-2 at 783; mean pLDDT Boltz-2 -0.05 / -0.17 / -0.23, AlphaFold 3 -0.01 /
+0.01, RoseTTAFold3 -0.10 / -0.01, OpenBind-0 +0.71 / +0.11 (its confidence moves UP at 261 tokens - unexplained). Ligand
bonds, 5CAJ + ATP + GOL over 12 seeds, off -> on: Boltz-2 0.0508 -> 0.0503 A, AlphaFold 3 0.0442 -> 0.0451, OpenBind-0
0.0503 -> 0.0533 (the one to watch). Two gate cases moved and are re-recorded for this reason: af3-6mrr (no alignment:
pLDDT 87.57 -> 87.01, 0.603 -> 0.623 A to the crystal; over 12 seeds inside the spread, pLDDT -0.29) and af3-glycan
(ligand 0.018 -> 0.035 on the gate's seed; over 12 other seeds 0.0196 against 0.0193, none above 0.025).
**NOT Helico** (recognised by its contact table, each call): its structures stay inside the spread but its mean pLDDT falls
2.5 on every seed (87.91 -> 85.40 over twelve on 6MRR). `AF3_GT_E8=0` is the f16 form everywhere.
(A trap on the way: a harness run with LF_DUMP_DIR set overwrote its own reference through the launcher's dump site -
dev/kbench.h now pins LF_DUMP_CALL to -1.)

**Three 16-bit launch rules that were restricted to 114-SM cards, opened for this card's 132 (GH200, 2026-12-13 night).**
Found by building the H100A branch here twice - as it is, and with its 23 `sms == 114` rules opened - and comparing both
with this branch: opened, that branch is byte-identical to itself and 2.5-7% faster on five models, and against this branch
it was 7.5-8.3% faster on OpenDDE's 16-bit path. Three of those rules were already in this tree from earlier merges, closed:
`hopperTriangle16` (pairtrack.cuh: the 16-bit triangle on ESMFold2's Hopper kernels without the gate tensor), tinw90's
direct form (tinw90.cuh) and the 384-channel bf16 input GEMM's card test (triingemm.cuh). Opened for 132 SMs, whole fold on
the 16-bit path, 261 / 522 / 1,044 tokens: **Chai-1 -10.0 / -10.5 / -10.2%, Protenix-2 -10.4 / -10.2 / -9.3%, OpenDDE -6.2 /
-7.2 / -6.7%**; OpenDDE-v2 and IntelliFold-2 level. Against 28175e1 over 261-1,305 tokens: Chai-1 16-bit 1.67x -> 1.86x,
OpenDDE 16-bit 1.13x -> 1.20x. Outputs are not the old bytes (other kernels): `dev/seedspread.py` against main passes for
Chai-1 and OpenDDE --no-fp8 at 261 and 522 tokens with mean pLDDT +0.00 / -0.00 / -0.00 / +0.00, no 8-bit site under
--no-fp8, OpenDDE's default path passes at 522 (-0.15, as before) and is level in time. Two gate cases move and are
re-recorded for this reason: protenix2-6mrr (0.676 -> 1.542 A to the crystal on the gate's seed - this fold has two
states across seeds in BOTH builds, 0.7-1.76 A to the anchor, and over 12 seeds the two builds' distributions and mean
pLDDT are the same) and af3-glycan (ligand 0.035 -> 0.024).
Also measured in that comparison and still to take: the H100A branch's confidence head at long inputs (everything outside
the trunk and sampler is ~260 ms there against ~360 here for AlphaFold 3 at 1,044 tokens) and its 16-bit long-input
attention (trunk 6,755 against 6,895 ms).

**How crude may the early recycles be? (GH200, 2026-12-13 night; dev/ideas-gh200.md #12.)** `AF3_DRAFT_NOISE=<f>` adds
Gaussian noise of f x the tensor's rms to the pair and the single after every pass but the last. AlphaFold 3, 11 passes,
seeds 1-3 x 5 samples, same-seed distance of the final structure to the clean run:
| noise a pass | 261 tokens: CA RMSD median / max, mean pLDDT | 522 tokens: each chain alone, median / max, mean pLDDT |
|---|---|---|
| 0 | - , 97.11 | - , 91.87 |
| 5% | 0.04 / 0.06 A, 97.12 | 0.30 / 1.00 A, 91.93 |
| 10% | 0.06 / 0.10 A, 97.07 | 0.28 / 1.29 A, 92.07 |
| 20% | 0.13 / 0.20 A, 96.98 | 0.48 / 1.10 A, 92.04 |
| 50% | 1.37 / 2.59 A, 73.25 | broken (16 A, NaN) |
Clean runs at DIFFERENT seeds are 0.22-0.48 A apart at 261 tokens and 0.54-1.15 A (each chain) at 522. So ten of the
eleven passes tolerate an error of 10-20% of the representation before the last pass's output leaves the seed spread:
the recycles are an iterative refinement, and only the last one has to be precise. (The 8-bit forms in use put ~2-5% on a
pass's output.)

**2:4-pruned weights in the early recycles (GH200, 2026-12-13 night; dev/ideas-gh200.md #12).** `AF3_DRAFT_SPARSE=1`: every
trunk weight of 16,384 elements or more (1,397 tensors, 150.5 M elements) keeps the two largest magnitudes of each
consecutive quartet for passes 1-10 and is restored for the last pass (graphs off in this mode: a capture cannot rebuild
the forgotten weight views); `=2` is the same machinery without pruning, `=3` prunes every pass. AlphaFold 3, 11 passes,
seeds 1-3 x 5 samples, same-seed distance to the clean run (each chain alone at 522 tokens) and mean pLDDT:
| arm | 261 tokens | 522 tokens |
|---|---|---|
| control (no pruning) | 0.02 A, 97.12 (clean 97.11) | 0.09 A, 91.91 (clean 91.87) |
| pruned passes 1-10, exact last pass | 0.19 A (max 0.26), 96.24 | 0.63 A (max 1.36), 91.40 |
| pruned every pass | 1.26 A, 84.91 | 1.52 A, 81.22 |
Clean runs at different seeds: 0.22-0.48 A at 261, 0.54-1.15 A at 522. `dev/seedspread.py` against main (4 seeds x 5): 261
tokens PASS (mean pLDDT -0.90); 522 tokens FAIL by a hair on the each-chain test (median 0.85 A against 0.71, p = 0.045;
the whole-complex tests pass; mean pLDDT -0.61). So pruning EVERYTHING for ten passes is just over the line at 522 - the
schedule needs to be a little gentler (fewer pruned passes, or only the heavy products) - but the last pass repairs most
of what pruning every pass destroys (pLDDT 84.9 -> 96.2, 81.2 -> 91.4).
What it could buy: only products with a WEIGHT operand can be sparse (transitions, input / output projections, the MSA's);
the contraction and the attention's two products are activations on both sides. Those weight products are ~400 ms of a
2,720 ms Boltz-2 fold at 522 tokens; at twice the tensor rate for ten of eleven passes that is ~6-7% of the fold, and each
kernel has to be rebuilt with the WEIGHT as the sparse A operand (64 output channels an instruction) and the activations
as B from shared memory - the reverse of every product kernel here. Not started; the measurement that decides it is one
sparse product in a harness (does `wgmma ... sp` deliver its rate on this card under the power cap?).

**The sparse tensor-core instruction on this card (GH200, 2026-12-13 night; dev/probes/wgmma_sp.cu).** One warpgroup an SM,
A in registers, B in shared memory, eight chained products an iteration covering K = 128 of an m64 n128 product,
`wgmma.mma_async.sp.sync.aligned.m64n128k32.f32.f16.f16 d, a, b-desc, meta, 0, 1, 1, 1, 0` (and `...k64.f32.e4m3.e4m3 d, a,
b-desc, meta, 0, 1, 1, 1`) - both assemble and run on sm_90a. Dense-equivalent rate (the K covered, as if dense):
| form | TFLOPS-equivalent |
|---|---|
| f16 dense, k16 x 8 | 511-782 (by code layout; 782 alone in its binary) |
| f16 2:4 sparse, k32 x 4 | 880-957 |
| e4m3 dense, k32 x 4 | 939 |
| **e4m3 2:4 sparse, k64 x 2** | **1,657** |
So the instruction does deliver: e4m3 sparse is 1.76x e4m3 dense and 2.1-3.2x f16 dense. The sparse operand is A - here
the WEIGHT, in registers with its metadata word - and the activations are B from shared memory: the reverse of this
port's product kernels (activations in registers, weights streamed through shared memory), with 64 OUTPUT channels an
instruction. With the early-recycle result above (ten pruned passes + an exact last one inside or at the seed spread),
this is a real form for the first ten passes of the weight-operand products; each such kernel has to be rebuilt for it.

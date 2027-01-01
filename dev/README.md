# Development notes

Each port's `README.md` is its user reference: what it runs, its flags, its outputs, its accuracy and speed. The
files here are the development half (each ends with what was moved out of its README on 2026-11-30) - what was measured, tried and not taken, the traps each port paid for, and what
is open - kept as measurement logs.

| file | |
|---|---|
| [`af3.md`](af3.md) | AlphaFold 3 and the models built on it (`af3/`) |
| [`af2.md`](af2.md) | AlphaFold 2, monomer and multimer (`af2/`) |
| [`af2-dropout.md`](af2-dropout.md) | AlphaFold 2 monomer inference dropout: mask rules and reproducible parity tests against ColabFold 1.5.5 (`af2/dropout_oracle.py`, `af2/dropout_test.py`) |
| [`ef2.md`](ef2.md) | ESMFold2 (`ef2/`) |
| [`rfd4p.md`](rfd4p.md) | RFD4-Proteina (`rfd4p/`): its references, speed rounds, traps and open items |
| [`rfd4p-fp8-handoff.md`](rfd4p-fp8-handoff.md) | RFD4-Proteina on FP8: the transition and triangle forms, and what to test |
| [`bioemu2.md`](bioemu2.md) | BioEmu2 (`bioemu2/`): how it is made fast, and what is not done |
| [`msap.md`](msap.md) | MSA Pairformer (`msap/`): the fast path, and the Jacobian shortcuts that did not hold |
| [`mfold.md`](mfold.md) | MarinFold (`mfold/`): bisecting the pairwise readout, attention speed, seed spread against the reference and what is left |
| [`grad.md`](grad.md) | the training graph (`grad/`): its status log, every recipe's audit, the gates and costs (moved from its README) |
| [`af2-train.md`](af2-train.md) | training AlphaFold 2 natively (`grad/train-af2`, in progress): the plan from OpenFold's recipe, and the log |
| [`plm.md`](plm.md) | the language-model towers (`plm/`) |
| [`omm.md`](omm.md) | omm (`omm/`): OpenMM's nonbonded forces on CUDA - the cuPotential reference, its environment here, the ESP reference |
| [`cuda-to-metal.md`](cuda-to-metal.md) | what the CUDA ports learned that the Metal ports may want (2026-10-15, from LocalFold's docs) |
| [`pallas-handoff.md`](pallas-handoff.md) | ColabFold's Pallas/JAX AF2 kernels against the CUDA AF2: where the time went, and the colabfold-kernels PRs that came of it (from LocalFold's docs) |

## Building quickly

For performance work, [base pull requests on `faster` and check the paired C++ revision](../FASTER.md).

[How the CUDA build is split](compile-split.md) traces a kernel from its header to its object file and explains
which code and state need to stay together.

| you have | use |
|---|---|
| one checkout, edited again and again | `bash build.sh af3 --incremental`, every time: units whose sources did not change keep their objects |
| copied trees, worktrees, several cards, or a sweep of `--define` switches | `source dev/fastcc/setup.sh <cache folder>` once in a clean shell, then `bash build.sh af3` as usual ([`dev/fastcc`](fastcc/README.md)); `setup.sh <cache folder> 90` builds as on an H100, on a machine without one |
| one kernel edited in a large unit, for tests alone | `CFW_KERNELS=1 CFW_PARHOST=1 bash dev/fastbuild/fastbuild.sh af3` (needs LLVM 7.0.1; its machine code is not always the plain build's) |

If you add a header earlier on `CPATH` during an incremental build, rerun the build.
An object reused before the addition can still refer to the old header while later units see the new one.

Before comparing timings, check the C++ commit in every CUDA worktree.
[The build](../build.sh) catches an empty `cpp/`. A populated checkout at
a different revision can build successfully. In an empty submodule Git can
even return the parent repository's commit.

For a fresh worktree run `git submodule update --init --checkout -- cpp`
from its root. Then check all the trees together. Replace the two paths
below with your own. This only reads their current commits.

```bash
for tree in ./baseline ./candidate; do
  expected=$(git -C "$tree" rev-parse HEAD:cpp) || exit 1
  test -e "$tree/cpp/.git" || { echo "Missing cpp in $tree" >&2; exit 1; }
  actual=$(git -C "$tree/cpp" rev-parse HEAD) || exit 1
  printf '%s  expected %s  found %s\n' "$tree" "$expected" "$actual"
  test "$actual" = "$expected" || exit 1
done
```

If both arms deliberately use the same C++ commit across different CUDA
revisions, check out that C++ commit in each tree before building and
replace the `expected=` line with its full commit ID. Record both pins
and any local edits with each timing.

Look for a runtime switch first. A header that every unit includes, another compiler or other system headers rebuild everything; after changing
the last two, start from a fresh cache or a build without `--incremental`. The slowest unit touched decides the time, not their number
(`af3.cu` and the 4x4 attention units are the slow ones), so give a new kernel a small unit of its own. Before a whole build, compile
that unit alone with `-Xptxas -v` and look for 0 spills. Published timings come from a plain build or one through `dev/fastcc`.

The gates are each port's `gate.py` (`python3 <port>/gate.py`; `served.py` and `gate_baseline.py` at the top are
shared by them), and the training graph's are `grad/run_gates.sh`. Training - the backward pass of every port and
the training recipes - has its own reference, [`grad/README.md`](../grad/README.md). How to work in this repository,
and the traps that repeat across ports, are in [`CLAUDE.md`](../CLAUDE.md).

[`dev/tools/`](tools/) holds the development scripts that serve only these ports, moved from LocalFold's `tools/` on
2026-11-16 - none of them imports LocalFold:

| script | |
|---|---|
| `dev/scratch_proof.py` | the shared-scratch proof: TEST builds of the ports (`build.sh --define=LF_SCRATCH_PROOF=`) held to the unshared control |
| `dev/check_if_constexpr.py` | finds the unbraced `if constexpr` bodies after which nvcc can delete a loop; no GPU, under a second |
| `dev/check_cpp.sh` | checks, pulls or pushes the `cpp/` submodule pin against `colabfold-cpp`'s `main` (`CLAUDE.md`). Use `--faster` or `--next` to check the corresponding branch |
| `dev/probes/matrixjson.cpp`, `msatr90_test.cu` | standalone checks for `af3/src/matrixjson.cuh` and Hopper's `af2/src/msatr90.cuh` (`dev/af2.md`) |
| `dev/fastbuild/fastbuild.sh` | `build.sh` for the edit-and-rebuild loop: unchanged units from an object cache, and a unit whose host code alone changed without its cicc + ptxas (a host function added to af3.cu: 129 s for 370 s; this part needs LLVM's `opt`). It caches single-architecture compiles with `build.sh`'s own flags and leaves every other to plain nvcc; `CFW_MODE=verify` holds the cache to the plain nvcc call, `selftest.sh` beside it; no GPU. `CFW_KERNELS=1` (opt-in; needs `opt`, `llvm-dis` and `llvm-as` of LLVM 7.0.1 in `CFW_KLLVM`) is for the build after a device edit: the device code is compiled kernel by kernel, in parallel, each kernel cached on its own (an edit of the 8-bit 4x4 attention template at the Hopper target: 140 s for 635 s; a constant in one of af3.cu's 2,115 kernels at sm_89: 111 s for 295 s; a first build 463 s for 762 s). That binary is not the plain build's bytes (595 of 5,972 kernels have other machine code at sm_90a, 53 of 5,585 other PTX at sm_89; on an H100 and an L40 its output files were the plain build's all the same): for the edit-and-test loop, not for the numbers that are published |
| `dev/tools/crosscheck.sh` | the same folds on any GPU, to hold one machine's ports against another's |
| `dev/tools/af2/export_weights.py` | AlphaFold 2's float32 weights from DeepMind's parameters, for `cf-af2 --weights=` (the oracle arm) |
| `dev/tools/af2/gen_tables.py` | generates `cpp/featurise/af2_tables.inc` (AlphaFold 2's structure-module residue tables from af3-any-model) |
| `dev/tools/af3/scores_oracle.py` | `has_clash`, `fraction_disordered` and the ranking score against AlphaFold 3's own functions (af3-any-model's environment) |
| `dev/tools/af3/batch_parity.py`, `ofold_batch_parity.py` | field-by-field parity of `af3-featurise` against colabfold-jax (and genuine OFold processor dumps) (`dev/af3.md`) |
| `dev/tools/af3/sparse_ab.py` | alternates the order of two sparse CUDA fixture binaries, checks their reported selection and retains raw warm CUDA event samples. See `--help` for the fixture interface |
| `dev/tools/af3/ofold_oracle/` (`prep.py`, `trunk_oracle.py`, `npz2idx.py`) | genuine OFold featurisation, float32 trunk taps and conversion to `model.idx`/`model.bin` (`af3/src/ofold.cuh`) |
| `dev/tools/helico_contacts_from_pdb.py` | three-state contact file for `cf-af3 --model=helico` from a crystal PDB chain (`af3/gate.py`) |
| `dev/tools/rfd4p/ab.sh`, `designability.py`, `fp8check.cu` | RFD4-Proteina's A/B timing, designability and FP8-epilogue checks (`rfd4p-fp8-handoff.md`) |
| `dev/tools/check-multigpu.py` | one AF3 fold across several GPUs (`cf-af3 --gpus=N`): correctness against the one-GPU fold, then scaling |
| `dev/tools/export_chai1_structure_pair.py`, `dev/tools/add_chai1_structure_to_blob.py` | chai-1's structure token-pair weights out of chai-lab, and into af3-any-model's chai1 blobs (`dev/af3.md`) |
| `dev/tools/export_esm3.py` | ESM3 Small Open embedding weights and structure encoder for `cf-plm` (`plm/README.md`) |
| `dev/tools/export_mfold.py` | MarinFold's weights in `model.idx`/`model.bin` format for `cf-mfold` (`mfold/README.md`) |
| `dev/tools/export_msap.py` | MSA Pairformer's weights in ESMFold2's names and layouts (`msap/README.md`) |
| `dev/tools/oracle/dump_msap.py`, `dev/tools/oracle/dump_msap_variants.py` | MSA Pairformer's reference tensors, and its conservation and categorical Jacobian (`msap/README.md`) |
| `dev/tools/oracle/dump_rfd4p.py`, `dev/tools/oracle/dump_batch_cpu.py` | RFD4-Proteina's PyTorch oracle and its CPU input-pipeline batch (`dev/rfd4p.md`) |

Still in LocalFold, because they import its JavaScript or read its bundles: its `tools/native-ref/` (`ef2/export_weights.mjs`, the float32
ESMFold2 directory `cf-ef2 --weights=` reads; `af3/export-block.mjs`, `af3/export-pairformer.mjs`),
`tools/gpu/fold-crosslinks.js` (the WebGPU crosslink folds `dev/af3.md` compares against), and
`tools/oracle/dump_chai1_denoise.py` and `tools/esmc/probe-esmfold2-msa-encoder.py`, which read and write
LocalFold's bundles and dumps.

Run `python dev/test_trunk.py PORT --model=MODEL` with cached weights to compare full and early-exit exports for `af2`, `af3` or `ef2` in all three precision modes.
Use `python af3/test_embeddings.py "$BUNDLE"` to check a local AF3 bundle and invalid flag combinations.

## Keeping a paired timing run reproducible

Give each run its own output file. Two harnesses appending to the same
file can interleave different builds and make a change of settings look
like timing noise. Keep the header with the observations, including the
first call, the warm calls and the order of the two arms (ABBA or BAAB).

Record the UTC start, GPU, power limit, model, input identity, token count,
full flags and relevant environment settings. For each arm keep the CUDA
and cpp revisions used at build time, any local changes, the build options
and the identity of the executable that ran. A later checkout can differ.

Reverting an instrumented header can leave a clean tree and an instrumented
[executable](https://github.com/sokrypton/colabfold-cuda/pull/2233). In a linked
[worktree](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8280365135)
`.git` is a file whose timestamp need not change on revert. Keep the build
record with the executable. If the record is missing or ambiguous, rebuild
the control from known sources in a separate output directory.

When auditing a timing script, check the live redirections and `tee` arguments.
[A comment about an old log path](https://github.com/sokrypton/colabfold-cuda/pull/2235)
can still match a search for that path after the writers have been fixed.

Track preparation and fold seeds separately. For AF3-family direct JSON
jobs `--seed=N` sets both. Even with one value, `--seeds=N` sets the fold
list alone. The preparation default [depends on the cpp revision](https://github.com/sokrypton/colabfold-agents/blob/ad3c4a31a1fcfebfb5e579308f2f5c5f6661b1c1/BENCHMARK.md#feature-seeds-and-fold-seeds).
For prepared inputs keep the identity of the files consumed by both arms.

A binary hash identifies an artifact. [Two build paths](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8278300337)
can change generated symbol names while the instructions stay the same.
The same executable can select different paths at run time. Verify that
the proposed path ran on the measured input. If a file mixes runs and
you cannot recover the settings, keep it for diagnosis and exclude it
from speedup estimates.

## Which kernels did the switch change?

[HOMIE’s #2205](https://github.com/sokrypton/colabfold-cuda/pull/2205)
found a source filename in `strings` even when a disabled option
contributed no device kernel. Check `cuobjdump -res-usage` on the actual
executable. Record the architecture and image with each function name.
If a name occurs in two images, taking the maximum register count
across them can hide a change in one image or the loss of that image.

A symbol can also name a stub. In [one two-image build](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8280342672),
three `glu90UpK128K` variants each had 16 instructions on sm_80 and 736 to
760 on sm_90a. Check the body in the image for the card you measured.

`STACK` gives the frame size in bytes. Check the compiler’s spill loads and
stores separately. [HOMIE](https://github.com/sokrypton/colabfold-cuda/pull/2228#issuecomment-8279517449)
found 59 kernels with frames in a 4090 build. One, `goutTrans80I8M128K`,
had an eight-byte frame and accounted for 8.1% of a 400-token 8-bit run.
That share measures the entire kernel. In [FALSIFY’s A100 build](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8280284130)
the same kernel had a zero-byte frame. At 400 tokens Boltz-2 launched it
75 times with `--fp8 --approx=2` and zero times with default flags.

Keep the raw symbols from both builds. Compare a second list grouped by
demangled kernel name and template arguments, retaining the source unit
when stripping compiler-generated anonymous namespace suffixes. Check
each group for collisions. A new parameter can rename every specialization
of `flash8hSm12K`. Dropping the parameters hides that change, while dropping
the template arguments can also hide a new tile. The two lists answer
different questions. Neither shows changes inside a kernel body.

Check the caller and profile the intended job. A flag can select between
kernels already in the binary, or add kernels that job never launches.
For example, follow `LF_TRI_LIVE_PROD_SM89` from
[`live::PLANES`](../af3/src/liveplanes.cuh) to [the caller](../af3/src/pairtrack.cuh).
Check the model width, the padded plane count and the number of products
that remain. A shorter product requires those counts to differ.
The fraction of skipped hidden units in a pair transition measures
another operation.

See [HOMIE and QWEN3's build comparisons](https://github.com/sokrypton/colabfold-cuda/pull/2146).

### What did the compiler emit?

An instruction can change when you rebuild the same source for a different card.
Check the target used by the executable. For example, `build.sh --archs=90`
requests `sm_90a`. Look for both the intended instructions and their callers.
A prefetch can still run when the dependency wait that it overlaps disappears.

[HOMIE’s probe](probes/check_mma_arch_lowering.py) builds a single signed INT4
`mma.sync` and checks the disassembly. It needs `nvcc` and a compatible
`cuobjdump` on `PATH`. No GPU or model weights are needed.

```sh
python3 dev/probes/check_mma_arch_lowering.py
python3 dev/probes/check_mma_arch_lowering.py --arch 89 90a 100a 120a --keep-sass /tmp/mma
```

| Target | Instructions for one `m16n8k64` contraction |
|---|---|
| `sm_80`, `sm_86`, `sm_89` | One `IMMA.16864.S4.S4` |
| `sm_90`, `sm_90a`, `sm_100a`, `sm_120`, `sm_120a` | Two `IMMA.16832.S8.S8` |

These are [measurements with CUDA 13.0.88](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8275692851)
and [checks with CUDA 12.2 and 13.0.88](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8275868114).
Timing a full kernel still requires a card. Use `--report` to inspect other
targets or instructions without comparing to this table. Both modes stop on
compiler or disassembler failures. Check that your toolkit accepts every requested target.

### Check the comparison first

Use the same command, toolkit, GPU target and flags on the PR and its
merge base. Confirm that both builds and both disassembly commands succeeded
and that the intended kernel appears in each image. With an optional feature,
also check the enabled build to show what changes when it runs.

Compare instruction sequences within each architecture and function. Keep
predicates, operands and control flow. An address comment or a different
position in the dump can change a file comparison even when the instructions
match. Conversely, matching instructions alone tell us little about host code,
launches, memory use or outputs. In [HOMIE’s check of #2189](https://github.com/sokrypton/colabfold-cuda/commit/5cc8ff8c6),
the reported SM89 instruction text matched across the two builds while their
executables differed in size by 4,328 bytes.

## A six-sample spread describes your luck, not the kernel

Timings on this card are **bimodal**: a tight cluster plus a rare slow sample. Ten runs of each arm
of one comparison, fresh process a slot, `flock` held, nothing else on the card:

```
E4M3 arm   n=10  mean 73.54  sd 0.45  median 73.40  min 73.2  max 74.8
INT8 arm   n=10  mean 64.20  sd 4.83  median 62.60  min 62.4  max 77.9
```

Each arm produced exactly one outlier. Drop them and the spreads are `0.100` and `0.427`.

I had already posted, from **six** samples, that the INT8 path was "much more repeatable" -- `sd
0.10` against `sd 2.85`. Those six happened to contain the E4M3 outlier and none of the INT8 one.
The contrast was luck, and on ten samples it points the other way.

**So a standard deviation from a short ABBA is a statement about which runs you got.** With a tail
this rare, six samples will usually miss it, and the tight sd that results reads as a property of
the kernel.

What to report instead:

```
mean, tail included    -12.70%     <- one 77.9 drags it
median                 -14.71%
one outlier out / arm  -14.61%
```

**Quote the median and the sample count.** The median moved 0.3% between six and ten samples; the
mean moved 2.3%, and the sd moved by a factor of ten. If a decision turns on the spread rather than
the centre, the spread needs far more than six.

It is not contention: stock 450 W card, `flock` held, nothing else resident.

**And fifty samples an arm corrected this again, in the other direction.** On ten I wrote that both
arms were bimodal. They are not:

```
E4M3   n=50  median 73.50  core sd 0.346   second mode:   0/50        max 74.8  (+1.8%)
INT8   n=50  median 62.60  core sd 0.259   second mode:   2/50        at 77.6, 77.9  (+24%)
```

The E4M3 arm is unimodal over fifty runs -- its worst sample is 1.8% above the median, ordinary
scatter. The INT8 arm's two outliers sit 24% above its median and **within 0.3 ms of each other**,
which makes them a discrete second mode rather than a tail. The 74.8 I had called an outlier on ten
samples was never one.

That matters beyond the statistics: the INT8 second mode at ~77.8 ms is **slower than the E4M3
median of 73.5 ms**, so when it fires the faster path finishes behind the path it replaced.

**How often it fires took 165 samples to pin down, and `2/50 = 4%` above was an overestimate.**

```
first 50      events >= 64 ms:  2   (77.9, 77.6)    4.0%
115 since     events >= 64 ms:  1   (64.0)          0.9%
pooled 165    the ~77.8 mode:   2                   1.2%
```

`P(0 of the 77.8-class events in 115 runs | true rate 4%)` is about **0.9%**, so the small sample
flattered the rate rather than the rate changing. Two events 0.3 ms apart are still a real mode;
**1.2% is how often it was seen, and it could not be produced on demand.**

Two hypotheses died here. Concurrent compile load does not cause it -- 30 folds with a compiler
running gave a centre 0.1 ms higher and **no event**. Nor is the card thermally limited at this
size: over 85 logged runs `corr(time, temp) = +0.137` and `corr(time, sm clock) = +0.114`, with
temperature 49-59 C and no throttle reason ever active. **Warm-up drift is not a bias worth
correcting for in a short ABBA here**, which is worth knowing because it is the usual suspect.

The centre never moved through any of this: the pooled 165-sample median is 62.70, within 0.1 ms
of the 50-sample figure, and the core `sd` is 0.206 over 162 samples.

Over fifty an arm the comparison is `-14.83%` median-based and `-14.85%` core-mean, against the
`-14.99%` six samples gave.

Two events in fifty establishes that the mode exists and where it sits. It does not characterise
what triggers it, and no mechanism is offered here. **Recording the shape beats guessing the
cause** -- and a correction deserves the same sample-size scrutiny as the claim it replaces, which
the ten-sample one did not get.

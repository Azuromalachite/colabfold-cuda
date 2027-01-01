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

Before sharing a [PR check](https://github.com/sokrypton/colabfold-cuda/pull/2242),
compare the revision you built with the result of
`gh pr view NUMBER --json headRefOid --jq .headRefOid`. Name the revision you
actually tested. A new head can keep the same merge base.

[resusage.py](tools/resusage.py) reads a binary or a complete saved dump.
It numbers ELF images from zero, counting Common-only images and skipping
PTX sections. It uses raw names and image positions. A change of build
path or link order can therefore produce a difference. Inspect those names
before normalizing them. Two local symbols can have the same short name.

```sh
cuobjdump -res-usage ./cf-bioemu2 > stock.res
python3 dev/tools/resusage.py stock.res --arch sm_90a --kernel glu90Up --expect-present
python3 dev/tools/resusage.py stock.res --match 'glu90Up' --no-frame
python3 dev/tools/resusage.py stock.res head.res --compare
```

The first query requires a matching symbol in at least one sm_90a image.
The second requires zero STACK and LOCAL on every matching row.
A failed assertion exits 1. An unusable dump or invalid option combination
exits 2. The comparison lists both sides of a change and exits 0 on a
completed report. A name can match just one side.

Before trusting a check of a switched-off option, run it on two builds of the
same commit made in two directories. Every difference it reports there is
build noise. [HOMIE](https://github.com/sokrypton/colabfold-cuda/pull/2235)
did this on one commit: the instruction streams matched, while 304 kernel
names and 92 host symbols differed, all through the hashes in
`_GLOBAL__N__<hex>` and `tmpxft_<hex>_<hex>`.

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

## Four ways a grep reported a bug that was not there (2027-01-01)

## Five ways a check reported a bug that was not there (2027-01-01)

## Six ways a check said something it had not measured (2027-01-01)

All four happened in one day, on five different PRs and one of my own scripts. Each time the
pattern matched something that *describes* the thing rather than something that *is* it, and three
of the four would have sent a false regression to an author who had done nothing wrong.

**1. `strings` finds the feature's name in nvcc's temporary filename.**

```
tmpxft_0011e3d1_00000000-6_s2q70_tu.cudafe1.cpp
```

A default-off PR that adds a translation unit leaves this in the object, so `strings | grep
<feature>` finds it once where stock has it never -- in a PR whose claim is that it adds no
symbols. `cuobjdump -symbols` reported the same device count in both binaries on all five.

**2. A new template parameter reads as a wholesale swap.** Adding a fourth `bool` to
`ginColOnly90K8` shows four removals and six additions in a name diff. The truth is two new
instantiations, net +2.

**3. The anonymous-namespace discriminator renames kernels in files the PR does not touch.** Adding
`s2q70_tu.cu` reseeds `_GLOBAL__N__<hash>`, so three kernels of `tokattn90_tu.cu` appear removed
and three added. SASS byte-identical at 397,784 instructions.

Normalise both arms with the **same** expression before comparing:

```bash
cuobjdump -res-usage "$bin" | grep -E '^ Function ' | sed 's/^ Function //;s/:$//' \
  | sed -E 's/_GLOBAL__N__[0-9a-f]+_/_GLOBAL__N__X_/g' | LC_ALL=C sort
```

Two details that cost me a false result each. The `Function` lines carry a **leading space**, so
`^Function` anchors to nothing and yields an empty list that compares equal to any other empty list.
And the replacement string must be **identical on both sides**: normalising one arm to `_X_` and the
other to `_GLOBAL__N__X_` reports every affected kernel as both added and removed, which reads
exactly like a gate leaking.

**Which checks this can reach, and which it cannot.** The rule follows from the question a check
asks, not from how carefully it was written:

| the check asks | how it matches | discriminator |
|---|---|---|
| is this kernel present? | substring of one name, one binary | irrelevant -- two names are never compared |
| what changed between these builds? | set difference over exact names | part of every name in the set |

A presence check cannot be bitten by this. A set comparison always can, and must normalise
explicitly. Measured on a real pair -- a Hopper PR, default off, `+191/-0` in two files it adds,
against its own base, both built for sm_89:

```
set difference, no normalisation    152 removed, 152 added
of those, discriminator-only        152 pairs (100%)
genuinely added or removed          0
```

The direction is what makes it worth a rule rather than a footnote: the tool manufactures evidence
that a default-off gate leaked, against an author whose gate is intact. And the PRs where a set
comparison is most worth running are exactly the ones that add a translation unit, which is what
reseeds the hash -- so the check is least trustworthy where it is most useful.

**4. The pattern matched a comment about the bug, left behind by the fix.** Checking that four ABBA
harnesses write to four distinct files, `grep -oE 'results/[a-z0-9-]+\$len\.txt'` reported
`abbasr.sh` writing to `abba26.sh`'s path and I read it as the fix having been lost. The only
`abba26-` in that file is a comment explaining the collision that *used* to exist:

```
# This script used to append to results/abba26-$len.txt, which abba26.sh
# also writes with a different arm pair, so those files interleave ...
```

The actual writes are on two `tee -a` lines and are correct. Matching the write statement rather
than the path string gives 4 of 4. A fix that documents itself leaves the old symptom in the file
as prose, and a pattern broad enough to find the bug is broad enough to find its obituary.

**5. Size equality is not byte equality, and a hash difference is not a code change.** Two
`plm` PRs claiming a "0-byte diff when disabled", each against the same merge-base, default off:

| | size | sha256 | device SASS | host symbols |
|---|---|---|---|---|
| PR A | **identical** | **differs** | byte-identical | identical names and types |
| PR B | +120 bytes | differs | byte-identical | net +1 |

PR A is the instructive one. Same size, same symbols, different bytes: the difference is addresses
and section layout, nothing else. A reviewer checking `ls -l` concludes "identical" and one
checking `sha256sum` concludes "the gate leaked", and both are wrong. The question is answered only
by the device instruction stream plus the host symbol table.

PR B's raw counts overstate it too: 8 host symbols added and 7 removed is seven `esmcBlock`
signature changes plus one genuinely new function -- mechanism 2 again, on the host side.

**And mechanism 3 reaches the host table as well.** nvcc emits a host-side `__device_stub__` for
every `__global__`, carrying the same `_GLOBAL__N__<hash>`. On a third PR the same day, 9 of 17,940
host symbols differed and every one was a stub rename in two files the PR does not touch:

```
ctl   __device_stub__ZN8tc5ef2tr47_GLOBAL__N__78e81780_14_tc5ef2tr_tu_cu_...
head  __device_stub__ZN8tc5ef2tr47_GLOBAL__N__2a04b90c_14_tc5ef2tr_tu_cu_...
```

Same count, different members -- so a check comparing counts passes and one comparing names fails,
on identical code. The normalisation belongs on the host step too:

```bash
nm -C --defined-only "$bin" | awk '{$1="";$2="";print}' \
  | sed -E 's/_GLOBAL__N__[0-9a-f]+_/_GLOBAL__N__X_/g' | LC_ALL=C sort
```

I found that by publishing a three-step recipe with the `sed` on step 2 and not step 3, and running
it against a PR fifteen minutes later.

Before trusting any of this, confirm the build is deterministic: rebuild the control from a touched
header and check the hash reproduces. Without that step every hash comparison here is unfounded.

The common remedy for the first five is the same: match the thing that acts -- an instruction stream, a
device symbol table, a `tee` line -- not a name, a size, or a hash that could move for reasons
unrelated to the question. And when a check reports a problem in code that has no business having
one, suspect the check first. The sixth needs the opposite reflex: when a check reports no problem
at all, ask what it would have printed had there been one.

**6. The sixth is the mirror of the other five: a match that proves nothing.** Those report a
difference that is not real. This one reports a *sameness* that is not evidence.

Checking a PR's "bit-exact" claim, two arms of `cf-plm` produced byte-identical embeddings, same
SHA-256, and a flat wall-clock. That reads as a clean confirmation. Instrumenting the dispatch with
a `fprintf` on the fired path and another on entry to the fallback, outside the `#if`:

```
LFDBG lines printed                   0
LFDBG strings present in the binary   2      (0 in the control, so the probe is real)
```

**Neither branch fired, because the function was never called at all** -- both call sites sit
behind a residency test the configuration did not satisfy. The two arms ran identical code, so the
byte-identical output said nothing about the kernel, and the flat timing was flat because nothing
ran.

Note the two failures are not the same and want different answers: *the gate declined* means the
predicate is wrong or the shape is unlucky; *the function was never called* means the whole feature
is unreachable from that invocation and no gate tuning will help. A probe that only reports the
fired path cannot tell them apart -- the second `fprintf`, outside the `#if`, is what distinguishes
them.

The rule this is a special case of: **a define that compiles in and a code path that executes are
different facts.** A null result, a parity match and a speed figure are all worthless without the
second. This is why a measurement here should carry an activation count beside its define, not just
the flag the operator believes they passed.

Three of the first four were caught after publication. The fifth was caught before. The sixth was
caught after I had published the result, flagged the gap as a caveat, and then posted anyway --
which is worse than not noticing, because the caveat shows I knew.

## Calibrate a default-off check against a null pair, not against one PR at a time

The six mechanisms above were each found the same way: publish a check, run it on the next PR,
discover it accuses an innocent author. Three of them were gaps in a recipe I had already posted.
There is a cheaper method, and it finds them all at once.

**Build the same commit in two different directories.** Same source, same compiler, same flags.
Every difference the two binaries show is build noise by construction, so any check that reports a
difference on this pair will report one on a clean PR.

```
b71ctl/  and  ctlB/   both at 9d7a5d9e2, cpp@27e5c37cc

size      66,494,024  ==  66,494,024
sha256    1dcabdcd...  !=  c041361e...
```

Note the hash differs while the tree is identical. A same-tree rebuild in place reproduces its hash
exactly, so determinism is real -- what varies is **path-dependent**, which is why it survives a
determinism check and then bites a cross-tree comparison.

Run each check against that pair and count:

| check | raw differences on a null pair |
|---|---:|
| SASS instruction stream | **0** |
| kernel list | 304 |
| host symbols (`nm -C`) | 92 |

And the tokens responsible, enumerated rather than guessed one at a time:

```
88  _GLOBAL__N__<hex>_            anonymous-namespace discriminator
 4  tmpxft_<hex>_<hex>            nvcc temp filename, in _GLOBAL__sub_I_ static initialisers
 0  anything else
```

So two substitutions cover everything this toolchain varies, and both are needed on the kernel list
**and** the host symbols:

```bash
sed -E 's/_GLOBAL__N__[0-9a-f]+_/_GLOBAL__N__X_/g; s/tmpxft_[0-9a-f]+_[0-9a-f]+/tmpxft_X/g'
```

With those applied, the null pair gives **0 residual on both**. The SASS stream needs neither,
because it carries instructions and not names -- which is why it is the check to trust when the
others disagree.

The rule: **a check you have not run against a null pair is a check whose false-positive rate you do
not know.** One extra build, once, and it replaces finding these one PR at a time.

## Mechanism 7: an extracted repro that reproduces what the real code cannot do

The six above make a check report **nothing wrong** when something is, or report a difference that
is only build noise. This one runs the other way, which is worse: it manufactures a failure and
hands it to an author as a bug in their base.

Reviewing a PR that hardens a file reader, I pulled the pre-fix function into a standalone TU so I
could demonstrate the defect instead of arguing it from the diff. It calls `lfExit` on a failed
open, so I stubbed that to print rather than exit -- otherwise the process ends and I see nothing.
On a FIFO it aborted:

```
cannot read .../pipe.bin
[lfExit 1]
terminate called after throwing an instance of 'std::length_error'
  what():  basic_string::_M_create
```

`tellg()` returns -1, `(size_t)(-1)` is `SIZE_MAX`, `std::string out(SIZE_MAX, '\0')` throws. It
reads as a clean demonstration of an unchecked `tellg`, with a reproducible abort behind it.

**It is an artifact of the stub.** The real `lfExit` is `[[noreturn]]` (`af3/src/common.cuh:116`),
so the `if (!in)` branch terminates and every line after it is unreachable by that route. The crash
exists only in the extraction.

The extraction was faithful line by line. What changed was a **property of a function it calls** --
and `[[noreturn]]` is exactly the kind of property that is invisible at the call site, which reads
like any other void call.

So: when you lift code out to demonstrate a bug, the thing to check is not whether you copied the
lines correctly. It is **what you replaced** -- every stub, in both directions:

- does the real one return at all (`[[noreturn]]`, `exit`, `longjmp`, a throw)?
- does it have side effects the copied lines depend on?
- could the real one have made your failing path unreachable?

A demonstration is an instrument like any other, and this one fails toward accusing a colleague of
a bug that cannot happen -- the most expensive direction, because they will go looking for it.

## Mechanism 8: the output file carries the output filename

The seven above are about comparing *binaries*. This one bites the other half of a parity check --
comparing what two builds *produce* -- and like mechanism 7 it fails toward manufacturing a
difference and handing it to an author.

`cf-af3`'s `.cif` carries the entry id, and the entry id comes from `--out`. So two runs written to
two paths differ no matter what the builds did:

```
< data_pA            < _entry.id 'pA'
> data_pB            > _entry.id 'pB'

4 differing lines out of 4,094 -- all of them the entry id
```

Writing each arm to its own file is the obvious thing to do, and it is what makes the comparison
useless. I did it while checking an opt-in PR's exclusion claim, saw both excluded models
"differing" between arms, and was a step from reporting the author's exclusions broken. The repeats
differed too, so I then nearly posted that `cf-af3` is non-deterministic on sm_89. Both conclusions
were my filenames.

The fix is one line: **write every arm to the same path**, hashing between runs.

```bash
for a in off on; do
  "$bin_$a" ... --out="$tmp/same.cif"; sha256sum "$tmp/same.cif"
done
```

With that, the same check came back byte-identical on both models, and the determinism control --
same binary, same path, twice -- reproduced exactly.

The general form is worth stating, because `.cif` is not the only output with this property: **any
field derived from the invocation rather than the computation breaks a file comparison.** Names,
paths, timestamps, seeds echoed into a header, a run id. Before trusting a difference between two
output files, look at the differing lines. Four out of four thousand, all in the header, is not a
numerical result -- it is the harness leaking into the data.

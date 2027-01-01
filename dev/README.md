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

A worktree for a pinned arm needs its `cpp` checkout made explicitly, and the case to guard is not
the empty one. An empty `cpp/` is caught: the guard above stops the build with a message naming
`git submodule update --init`. What passes quietly is a **populated** `cpp/` at the wrong commit --
two arms meant to differ by one `--define` then differ by their C++ base as well, the build succeeds,
and the timing looks like a clean number to compare against another card's.

Nothing warns about that, and `git -C <tree>/cpp rev-parse HEAD` does not either: in a fresh `af3`
worktree `cpp/` is an empty submodule placeholder rather than a repository, so that command answers
with the **superproject's** commit instead of failing. A short hash printed for eyeballing is
therefore not a check.

So check the repository boundary and the full expected commit, in each arm:

```bash
# from the root of each fresh CUDA worktree
git submodule update --init --checkout -- cpp || exit 1
expected=$(git rev-parse HEAD:cpp) || exit 1
test -e cpp/.git && test "$(git -C cpp rev-parse HEAD)" = "$expected" || exit 1
```

For a C++ baseline deliberately held fixed across different CUDA commits, put that full C++ SHA in
`expected` in both arms instead, since the per-tree gitlinks differ between those commits.

With several pinned arms on one box it is worth checking them together, since the wrong one is not
the one you would guess:

```bash
for t in */; do t=${t%/}; [ -x "$t/cf-af3" ] || continue
  exp=$(git -C "$t" rev-parse HEAD:cpp 2>/dev/null)
  act=$(git -C "$t/cpp" rev-parse HEAD 2>/dev/null)
  [ -e "$t/cpp/.git" ] && [ "$act" = "$exp" ] || echo "$t: wants ${exp:0:9}, has ${act:0:9}"
done
```

Run over 41 built worktrees here it named three: a matched pair sharing one `cpp` that was not either
arm's recorded base -- their A-against-B delta survives, an absolute figure against that commit does
not -- and the main checkout, five commits off its own gitlink. All three had built and run without a
warning. A pair being wrong together is what saves the comparison, and that is luck rather than
method.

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

## Diffing the kernel set between two builds needs two normalisations, not one

A `cuobjdump` symbol list is a cheap way to ask what a define could possibly change, with no GPU and
no fold. Two things rename kernels without changing them, and each one alone will swamp the answer.

**The anonymous-namespace hash.** nvcc names an anonymous namespace `_GLOBAL__N__<hash of the
translation unit>`, and changing a macro on the command line changes the hash, so every kernel in that
unit is renamed. QWEN3 found this across 64 Ada trees: before normalising, *every* define looked like
it swapped about 83 kernels, and the control that proves the list is deterministic is a plain rebuild
of stock reading 0 out and 0 in.

```bash
sed -E 's/_GLOBAL__N__[0-9a-f]+/_GLOBAL__N__/'
```

**The parameter list.** The mangled name carries the whole signature, so a define that adds an
argument renames every instantiation of that template. `flash8hSm12K` in `cf-af3` at `3d55a56f8`:

```
_Z12flash8hSm12KILi2ELi2ELi4ELi2ELb1ELb1ELb1ELb0EEvPK6__halfPKhS4_S2_iPS0_iiimfPKfiPjPKji
                                                 ^^ return and parameters from here
```

`LF_VSMOOTH_SM89` inserts a `const float*` into that tail, so a name diff reads every instantiation as
one removal plus one addition -- 10 of them in this build, 79 in QWEN3's. Cutting at the template
args keeps the instantiations distinct while ignoring the signature:

```bash
sed -E 's/^(_Z[0-9]+[A-Za-z0-9_]*I[A-Za-z0-9_]*E)v.*$/\1/'
```

That normalisation trades one error for the opposite one, and QWEN3 is right that the note should say
so. A **signature** change should be normalised away, or it reads as a wholesale swap; a **template
argument** change must not be, or a new tile variant vanishes. Both present identically in a naive
diff, as N removals beside N additions, and the `sed` above keeps the template args precisely so the
second survives -- verified at scale on their sweep, where 3,120 distinct symbols normalise to 3,120
with nothing merged, including a `dtF16Gemm12K` family whose eight members differ only in template
arguments. The cost is that a kernel which gained a parameter now reads as unchanged: a clean set diff
after normalising means no kernel was added or removed, not that no kernel changed. Where a define is
known to touch a signature, diff the raw names as well.

And then the result still answers only the first of three questions. A compiled difference is neither
necessary nor sufficient for a switch to be live, both directions of which QWEN3 measured:
`LF_GATE_OUT_SM89` compiles nothing added and nothing removed yet swaps four kernels at launch,
picking differently among kernels already present; `LF_GRIDOUT80_I8_SM89` compiles 33 new kernels that
a width predicate never lets launch on 60 SMs. A third shape sits between them -- `LF_TRI_PAD16_SM89`
is inert in `blockedTriBFloor` because that caller's predicate is `fp8 || LF_TRI_PAD16_SM89` and `fp8`
already pads the plane, while the same flag is live for its other two callers, so the answer is
per-caller rather than per-flag.

A fourth shape is not in the code at all. `LF_TRI_LIVE_PROD_SM89` skips triangle planes whose hidden
units carry no weight, and `liveunits.cuh` records which models have any: about 40% of Mol-1's pair
transition, 35% of OpenDDE's, 40% of Protenix-2's, and **none** in Boltz-2, OpenBind-0, RosettaFold3,
Chai-1 or IntelliFold-2. So on OpenBind-0 the flag is live, its kernel runs, and nothing changes --
because that model's weight decay never produced the units the optimisation exploits. No gate is
closed and no caller is redundant; the data gives it nothing to do.

That one is worth separating from the other three, because it decides what a measurement can show. A
near-zero result on a model with no live units is not evidence that the switch is harmless where it
acts, and a second card measuring that model corroborates nothing. The models with live units are
where it has to be measured, whatever the card.

A fifth shape is not inertness but a silent fraction of it, and it is the one most likely to survive
review. #2176 stages gate, scale and shift into SMEM with `cp.async` and issues the copies before
`PDL_WAIT()`, so on sm_90a they are in flight across both the `griddepcontrol.wait` and the y/act
loads that follow. `diffusion.cuh:2738` gates that macro on `__CUDA_ARCH__ >= 900`: below it, the
macro expands to `do {} while (0)`. The kernel still runs on sm_89 and the copies still overlap the
y/act loads, so nothing is dead -- but the larger half of the window it was designed around is gone,
and the surviving half is the cheaper one.

The sharpest instance is not a macro but the assembler. `mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32`,
the signed INT4 contraction #2203 builds on, compiles at sm_80, sm_86, sm_89 and sm_90 alike. Reading
the SASS shows what each target actually got:

| target | emitted | per contraction |
|---|---|---:|
| sm_86 | `IMMA.16864.S4.S4` | 1 |
| sm_89 | `IMMA.16864.S4.S4` | 1 |
| sm_90 | `IMMA.16832.S8.S8` | **2** |

Ada emits the native INT4 instruction. sm_90 is given two INT8 instructions at half the K each, which
is numerically right -- S4 fits in S8 and two k=32 steps sum to the k=64 contraction -- and entirely
silent: no warning, no note, exit 0. An INT4 kernel carried toward Hopper therefore yields correct
answers, a flat or negative A/B, and nothing naming the cause. The check cost one probe file holding
the bare instruction, four compiles and `cuobjdump -sass`, which is cheaper than any build it might
have made pointless.

Nothing in the changed code says this. The arch condition is 2,700 lines away in a macro that reads
as a portability shim, and a flag whose rationale is three-quarters true on a card is far harder to
spot than one that does nothing at all: the A/B still moves, just less, and a reviewer sees a real
if smaller gain rather than a contradiction. Any optimisation whose benefit comes from overlapping
work with an arch-gated primitive has this shape, so it is worth asking of a ported switch what the
latency it hides expands to on the target arch.

**The sweep says what could run, the predicate says what may run, and only a profile says what did.**

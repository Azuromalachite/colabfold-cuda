# Protein language models: development notes

## Moved from the README (2026-11-30)

From the paragraph on how the towers are checked (the README keeps its first sentence):

Moving them here changed no fold: Chai-1 and ESMFold2 are byte-identical across the move.

The README's original reference to ESM-C's oracle checks read "(ef2/README.md, "Exactness")"; that section now lives
in dev/ef2.md, and the README links there.

## Matching folding inference

Standalone ESM-C uses ESMFold2's compiler flags and fused dual LayerNorm to preserve rounding.
ESM2 uses explicit CUDA intrinsics for division and softmax exponentials to match Chai-1's `--use_fast_math`.
Compare both paths on the same GPU with the same input, weights and precision.
Use `--no-fp8` if only one path has enough memory for the FP8 weights.

## Masked predictions

`cf-plm` masks one residue per copy, including the first and last but never BOS or EOS. Short copies share up
to 1024 wrapped tokens per group. Position numbers and attention restart at each BOS. ESM-C uses the learned
mask embedding. [ESM2](https://github.com/facebookresearch/esm/blob/main/esm/model/esm2.py#L78-L85)
zeros it and scales the other embeddings by `0.88 / (1 - 1 / (length + 2))`. Each tower hands the final
normalized row at the mask to the same FP32 projection, GELU, LayerNorm and decoder. The head runs once
per record. The log softmax includes every output column, even tokens with no residue name.

With NumPy and safetensors, run the [masked checks](../plm/test_masked.py) using the int8 tower directory
and a matching [head](../plm/README.md#masked-log-probabilities). The optional `--reference` takes the
complete local model directory, including config and tokenizer files. It uses PyTorch on CUDA with TF32
off and `esm` for ESM-C or Transformers for ESM2.

```sh
python plm/test_masked.py --refusals-only
python plm/test_masked.py --model=esmc-300m --weights="$HOME/.cache/localfold/af3am-esmc_300m" \
  --head=esmc300/model.safetensors --reference=esmc300
python plm/test_masked.py --model=esm2-3b --weights="$HOME/.cache/localfold/af3am-esm2" \
  --head=esm2/head.safetensors --reference=esm2
```

Check single-chain and FASTA output, replay on ESM-C, and that changing only the masked residue leaves its
prediction identical. Against the public FP32 checkpoints, compare the 20 standard residue columns in log
space and the full distributions in probability space. The checks allow a mean absolute log probability
error below 0.02 and a mean total variation below 0.01 on the 63-residue test sequence. The ESM-C
comparison passes `--no-fp8` so the same int8 path runs across cards.

The following results are from an A100 80 GB with CUDA 13.2, PyTorch 2.16, `esm` 3.5.1 and Transformers 5.27.1.

| Tower | Mean absolute log probability error | Mean total variation |
|---|---:|---:|
| ESM-C 300M | 0.00266 | 0.00131 |
| ESM-C 600M | 0.00214 | 0.00101 |
| ESM-C 6B | 0.00172 | 0.00081 |
| ESM2 3B | 0.00264 | 0.00126 |

These are means over one sequence. Individual scores can differ more, particularly when subtracting two log probabilities.

## ESM-C SAE checks

With NumPy and safetensors, `--refusals-only` checks the CLI and file formats without tower weights.
The default test adds the 300M tower for ties, chunk boundaries, old configs and non-unit normalization
statistics. For each `(name, K)` in `CASES` in [test_sae.py](../plm/test_sae.py), put `config.json` and
`layer_K.safetensors` in `snapshots/ESMC-<name>/` as in the [README](../plm/README.md#esm-c-sparse-autoencoders).
The SAE shards total 1.1 GB for `CASES` and another 10.3 GB for `HEAVY`.

```sh
python plm/test_sae.py --refusals-only
python plm/test_sae.py --snapshots=snapshots          # add --heavy for the full set
python plm/test_annotate_sae.py --annotations=atlas/uniref90_feature_table.parquet
```

The reference is Biohub's `esm==3.5.1` on CUDA with float32 PyTorch, TF32 off. Feed it the states exported
by `cf-plm` without the SAE so tower quantization cancels out. For `use_residual_update_instead_of_states`,
`esm` requests K−1 and K and subtracts the former, except at K = 0. The encoder centers each row, divides by
the sample standard deviation plus `1e-5`, subtracts `b_dec` and projects in FP32. The decoder stays on disk.

Compare the magnitudes at the returned IDs and in rank order with `atol=rtol=2e-5`. Require the same IDs
where the gap at k exceeds that tolerance. PyTorch can pick different IDs for ties. Stable sorts keep
the lowest IDs first across 2048-feature tiles. Scale after selection to preserve the order. The Atlas
test (NumPy and PyArrow, CPU only) checks the published table and rejects another encoder of the same size.

On an H100 NVL (CUDA 13.2, PyTorch 2.14.1+cu130), all 18 comparisons including `--heavy` passed. The largest
absolute difference at a returned ID was `9.54e-6` (6B, 131072 features). The int8 tower reads the matrices
through the requested block directly into their resident slots. Layer 0 skips the block allocation, saving 6.35 GB on 6B.

For 16 sequences of 1024 residues each, the [6B layer-60 example](../plm/README.md#atlas-annotations) took
3.02 s with all positive features and 2.04 s with `--top-k=3` on the same H100. Both are medians of seven
runs with cached weights, from starting `cf-plm` through writing the TSV.

## ESM3 Small Open parity

Build `cf-plm` and set `SNAPSHOT` to the local ESM3 Small Open snapshot containing `data/weights/` and `data/1utn.pdb`.
Generate FP32 references with the ESM SDK (`esm==3.4.3`) on CUDA, then test each blob, in a directory of its own. `SNAPSHOT` is `biohub/esm3-sm-open-v1` (it was
`EvolutionaryScale/esm3-sm-open-v1`).

```sh
python plm/test_esm3.py refs --snapshot "$SNAPSHOT"
python plm/test_esm3.py refs --bundle "$HOME/.cache/localfold/af3am-esm3" --int8 --require-bf16   # (what cf-plm fetched)
python plm/test_esm3.py refs --bundle <a directory holding lm/esm3.bin.zst> --require-bf16
```

Five 1UTN fixtures cover sequence alone, full coordinates, a 10-residue chain, a 32-residue chain with 24 missing frames and an extended chain with a missing frame.
Relative L2 limits are 1e-4 for standard exact, 0.005 for standard fast and 0.02 for both INT8 modes.
Omit `--require-bf16` to allow FP32 fallback, which must match exact output for the same bundle.

## Whether ESM-C's INT8 tower path runs at all is a property of the checkpoint (2027-01-01)

`esmc.cuh` reaches its resident-INT8 weight path -- `expandColumnsInt8`, and the three call sites
around lines 1276, 1318 and 1463 -- only through `M.isResident(towerKey(w))`, which in
`af3/src/common.cuh:2136` is:

```c
bool isResident(const std::string& k) const {
  auto it = index.find(k);
  return it != index.end() && it->second.kind == 'q';
}
```

So the tower entries in `model.bin` must be stored as `'q'`: INT8 codes plus a float32 scale a
column. **It is not a runtime flag and not a shape condition.** Any gate inside the expander --
alignment, row-block size, a `g >= 8 && (g & 7) == 0` fast path -- is downstream of an entry kind
the blob either has or does not.

The practical consequence, found the expensive way. With the `esmc-600m` blob that `--weights-dir`
fetches here (`esmc_600m.bin.zst`, 1.1 GB), an instrumented build printed **neither** the fast-path
line nor the fallback line: no tower took the `'q'` branch, so `expandColumnsInt8` was never called.
Two binaries differing only inside that function therefore produce byte-identical embeddings, the
same SHA-256 and a flat wall-clock -- a parity result that looks like a clean confirmation and
measures nothing.

So when testing anything in the INT8 tower path, **establish reachability before parity**:

```c
// on entry to the function, OUTSIDE any feature #if
{ static int n = 0; if (n < 3) fprintf(stderr, "reached g=%d in=%d out=%d\n", g, in, out); ++n; }
```

Outside the `#if`, because a probe on the fast path alone cannot distinguish *the gate declined*
from *the function was never called*, and those want opposite fixes. Confirm the probe's strings
are in the instrumented binary and absent from the control, or its silence proves nothing either.

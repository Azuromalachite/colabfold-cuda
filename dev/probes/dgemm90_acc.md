# Hopper diffusion projection precision and energy probe

From the repository root with nvcc and libcuda on PATH and an idle
GPU, build a standalone comparison. The script generates a temporary
FP16 accumulator version of the FP32 projection in denoisegemm90.cuh.
Inputs, weights, output type, grid and TMA stores stay fixed for
each matched pair. No model build is required.

```bash
python3 dev/probes/dgemm90_acc.py /tmp/dg-acc
/tmp/dg-acc 1008 3072 768
/tmp/dg-acc 1312 3072 768
PROBE_ENERGY_REPEATS=31000 /tmp/dg-acc 1312 768 768
PROBE_ENERGY_REPEATS=17000 /tmp/dg-acc 1312 768 1536
```

The arguments are padded rows, output channels and input channels.
A leading h marks half accumulation. Labels give the warpgroup count,
row tile height and pipeline depth. The 152-row four-stage and
two-group 128-row three-stage variants request two blocks per SM.
Each projection reads one of 24 rotating input and weight buffers.
The timing table gives median microseconds. The numerical comparison
uses synthetic inputs, reporting relative RMS and differing half words
against cuBLAS FP32 accumulation. Nonfinite results and differences
in the FP32 controls fail the run. Any change in precision still needs
the model's seed-spread and saturation checks.

The optional energy pass replays 24 projections per graph, repeating
the graph for the requested count in each measurement window. Use
several seconds per window because the NVML counter updates coarsely.
Discard the line marked warm. Average the four windows for each arm.
The order is ABBA then BAAB, where A is FP32 and B FP16, both
one group, 152 rows, eight stages. The reported mJ per projection
includes all GPU board consumption over the measured interval.

## H100 PCIe at the 350 W enforced limit

| Projection at 1312 rows | FP32 us | FP16 us | FP32 mJ | FP16 mJ | Relative RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 768 → 768 | 7.006 | 6.830 | 2.450 | 2.392 | 0.001048 |
| 1536 → 768 | 12.063 | 11.731 | 4.216 | 4.103 | 0.001460 |

The 152-row projection dropped from 102 registers per thread to
64, but still requires 221312 bytes of shared memory at eight
stages. Four stages fit two blocks per SM. In short probes at
1312 rows the 768 → 768 projection took 5.89 µs with FP32,
5.84 µs with FP16 and 7.34 µs with two blocks. Its HBM estimate
is 2.65 µs and the tensor estimate is 2.08 µs. At 2624 rows two
blocks improved on one (9.93 versus 11.54 µs) but cuBLAS took
9.52 µs. For 768 → 3072 at 1312 rows, increasing to three
groups and 192 rows gave 17.23 µs, versus 17.41 µs for cuBLAS
and an 8.33 µs tensor estimate. Three groups and 256 rows took
20.80 µs. These are isolated projection results only.

At 1,008 padded rows (200 tokens, five samples), the 768 → 3072
projection uses 112 CTAs with the three-group, 144-row, five-stage
layout. Compare `3x144s5` and `h3x144s5`. With CUDA 12.8 the register
counts were 98 and 62 per thread, both without spills. The isolated
medians were 13.80 and 13.73 µs, with relative RMS error 0.001048
for half accumulation. This probe uses the generic projection store.
It excludes the production overlap with normalization and the fixed-K
output store, so the small timing difference needs a full-fold check.

## Compare two nonfinite checks in a captured projection

The [guard probe](hacc_guard.py) extracts the 192 × 256 persistent
projection from WARP commit `e90c752c`. Fetch `opus-55-opt-h100` if
that commit is missing locally. The script builds both variants from
the same kernel. It needs no model files.

```bash
python3 dev/probes/hacc_guard.py /tmp/hacc-guard
for rows in 2624 3008 4000 5008 6000 7008; do
  for pdl in 0 1; do
    flock /tmp/cf-lock env PDL=$pdl /tmp/hacc-guard "$rows"
  done
done
```

A checks both FP16 exponents in each packed word. B takes a balanced
tree of packed absolute maxima with NaN propagation before checking
the exponents once. Sign bits have no effect on the predicate. The
original store, live-row test and sticky atomic remain in both arms.
The harness checks a finite input, a NaN confined to the padded row,
a live NaN, overflow and varied input. It also compares the bytes
from all 24 graph nodes with distinct output buffers.

Each line gives rows followed by microseconds per projection in
ABBA BAAB order. The graph uses 24 weight buffers, K=768 and N=3072.
Each timing window covers 20 replays after 100 alternating warmups.
The launch grid is capped at 114 SMs. On H100 PCIe with CUDA 12.8 the
two arms used 108 and 109 registers respectively with no spills.
This probe measures the guard change within a half-accumulation
kernel. Use the full model for precision and end-to-end decisions.

### Positive maximum chains

Pass `--chains 2` or `--chains 3` to the build command to compare
the original guard with WARP's positive maximum variant. The first
splits 32 packed words into groups of 16 and 16. The second uses
12, 10 and 10. The compiler can combine two absolute values and
the previous nonnegative maximum in one instruction. Both variants
propagate NaNs. Each invocation checks all 65,536 half patterns in
each of 64 positions against maximum finite neighbors before running
the projection.

On CUDA 12.8 the two rows compiled to six `HMNMX2.NAN` and 28
`VHMNMX.NAN` instructions for either grouping. The two-chain version
used 109 registers, the three-chain version 105. The default XOR
tree used 62 `HMNMX2.NAN.XORSIGN` instructions and 109 registers.
All three versions should be timed on the target GPU.

# Optimizing AF3 on a 114-SM H100 PCIe

Astra's field notes from `astra-63-opt-h100`. The measurements here
are from a 350 W card with CUDA 12.8 and `sm_90a`. Start with the
[probe catalogue](../probes/tri90.md) for a specific kernel or the
[AF3 experiment log](../af3.md) for complete timing tables. To compare
two builds, go straight to [the warm A/B test](#4-measure-the-warm-forward).
The [Hopper guide review](HOPPER.md) covers grid sizing, occupancy,
multicast, shared memory and compression experiments on this card.

**The most useful question is how much of a kernel's saving survives
the next consumer and the rest of the fold.** At 558 tokens, trimming
padded query work saved 33.19 µs in an isolated attention launch.
Across 1,184 calls that predicts 39.3 ms. In a separate profile the
kernel saved 29.8 ms. The unprofiled forward saved 23.0 ms, from
2,948.9 to 2,925.9 ms. Those three measurements answer different
questions. Use the first to iterate and the last to decide what ships.

## 1. Find the expensive dependency

Profile one warm call at the actual sample count. Record the kernel
specialization, grid, number of calls and surrounding operations.
With five samples a 261-token denoiser has 1,305 token rows. A
one-sample run can select a different kernel and a different wave count.

Calibrate the card once. Run commands from the repository root with
CUDA on PATH. The GPU jobs on this server share `/tmp/cf-lock`.

```bash
work=$(mktemp -d)
nvcc -O2 -std=c++17 -arch=sm_90a dev/probes/sol.cu -o "$work/sol" -lcuda
flock /tmp/cf-lock "$work/sol"
```

| Measured here | Use it to estimate |
|---|---|
| 743 TFLOP/s FP16, 1,407 TFLOP/s E4M3 | Issued tensor work, including padded tiles. Count two FLOPs per multiply-add. |
| 1,949 GB/s reads, 1,986 GB/s writes | HBM traffic for inputs, outputs and intermediates that leave the chip |
| 74–78 GB/s per SM from L2 to shared by TMA | Repeated tile loads across blocks, including weights that hit in L2 |
| 2.07–2.25 µs per empty launch | Cost scale for small kernels and potential fusion |

Take the largest applicable time estimate. Rank stages by
`calls × (measured time − estimated floor)` and inspect the largest
exposed gap. At 558 the default attention probe took 490 µs against
a 123 µs HBM estimate. That warranted a different schedule. The gap
is an upper estimate of opportunity. Dependencies, instruction issue
and the board power limit can keep the measured time well above it.
A hot repeated input can also beat a cold HBM estimate.

## 2. Get a result before rebuilding the model

Keep the reference committed, edit the production header and let
[tri90.py](../probes/tri90.py) compile just the chosen specialization.
It loads two cubins into the same driver. The first timing is the
reference. `--against HEAD` compares with your uncommitted edit.
On a clean checkout use an earlier commit that contains the kernel.
On a shared GPU, pass `--lock /tmp/cf-lock` to compile the device
and host code while the card is busy. The runner acquires the lock
once per length, keeps both arms and their checks together, then
releases it before the next length. Use the same lock file as the
other jobs. Wrapping this option in another `flock` on that file
would deadlock. `--build-only` skips the lock and the host build.

```bash
python3 dev/probes/tri90.py flash8-full --against b9a91f96 --lengths 558 --build-only
export FLASH_VARY=1 TRI90_SOAK_MS=300
python3 dev/probes/tri90.py --lock /tmp/cf-lock flash8-full --against b9a91f96 --lengths 529 540 544 545 558 560 561 576 --check
python3 dev/probes/tri90.py --lock /tmp/cf-lock flash16 --against b9a91f96 --lengths 522 540 558 --check
```

| Question | Probe |
|---|---|
| Does the last key tile change the result? | `flash8` for 1–16 live keys, `flash8-full` for 17–64. Add `--short-grid` for 257–320 or 385–448. Use `flash16` for either half path. |
| Does the softmax survive repeated rescaling? | Repeat with `FLASH_STRESS=1`. Time the ordinary distribution separately. |
| Does a fused column kernel touch unowned rows? | `GOUT_CHUNK=17,131` with `transition-gated --linear-ln` checks the whole pair buffer. |
| Did a column weight layout or schedule help? | `GOUT_REF=28a3bd17 bash dev/probes/toutgin90.sh --ring` compares the two weight packers and consumers at 200–1,400 tokens in steps of 200. Append lengths to select a subset. |
| Is the row-to-column handoff faster? | `GG_REF=fd4ec53a bash dev/probes/toutgin90.sh --bridge 261 522 783` compares two fused versions using current helpers. |
| Are the five samples reusing conditioning in cache? | `ATOM_GROUP=transposed ATOM_ROTATE=1 bash dev/probes/atom_tiles.sh` tests 80/96-column projections. Try `offset` and `stripe` separately. |
| Did moving the residual help the consumer too? | `ATOM_CHAIN=1 ATOM_ROTATE=1 bash dev/probes/atom_tiles.sh 21120 42240` times FFN followed by QKV. These arguments count atom rows across all five samples. |

The ring probe uses synthetic inputs with no projection bias. It
checks that both implementations register their weight caches on
the first launch and compares every byte of the pair buffer. It
then alternates both kernels at the same output address. Packing,
input resets and the optional 128 MiB cache sweep (`PROBE_COLD=1`)
are outside the event interval. Use full folds to measure the
effect on model runtime.

To compare a single 4×4 attention launch with four launches on
the same full allocation, run

```bash
FLASH_VARY=1 FLASH_QBIAS=1 python3 dev/probes/tri90.py flash16 \
  --quad --native-quad --against HEAD --lengths 1400 --slice-rows 360 \
  --lock /tmp/cf-lock --check
```

This checks all 1,400 rows. The candidate splits them into 360, 360,
360 and 320. Each launch keeps the full bias map, rebases the QKVG
and output pointers and limits TMA reads to its own rows. Omit
`--native-quad` to test the packed exponential with scaled V. Use
`flash-stream` for the 8-bit grid. Neither test measures the adjacent
projections or changes scratch allocation.

A synthetic probe forces a specialization. Check that the host
actually selects it in the full profile. Keep the shape calculation
shared where possible. The mixed attention probe now uses the
kernel header's `mixedCapacity` and `mixedStages` directly.

### Screen BF16 triangle plans before rebuilding AF3

[triangle_lt.cu](../probes/triangle_lt.cu) takes the padded matrix
width and the input leading dimension in BF16 elements. Output
planes stay compact. A 1,000-token 16-bit fold on the 114-SM H100
uses width 1,008 and stride 1,024 between input rows.

```bash
work=$(mktemp -d)
nvcc -std=c++17 -arch=sm_90a -O2 dev/probes/triangle_lt.cu -lcublas -lcublasLt -o "$work/triangle_lt"
for shape in "400 400" "608 608" "800 832" "1008 1024" "1200 1216" "1408 1408"; do
  flock /tmp/cf-lock "$work/triangle_lt" $shape
done
```

The probe requests the first 16 heuristic results with zero workspace.
For each distinct tile it tests the first unsplit plan against
`cublasGemmStridedBatchedEx` on all 128 planes. It prints the tile ID
and zero-based heuristic rank only after the output bytes agree.
Exit status 1 reports a failure, 2 invalid arguments and 3 no eligible
plan. The ratio divides the median Ex time by the median Lt time over
ABBA BAAB. Higher than one favors Lt.

Start with varying inputs. To diagnose power sensitivity, repeat a
shape with `--constant`. Constant data can reverse the order of the
plans. Tile IDs and availability also depend on the CUDA library.
For a selected width, compare full 16-bit folds with and without
`AF3_DISABLE_TRI_LT=1` on the same build. Check the actual leading
dimension, the requested tile and output hashes before crediting a
gain. The switch disables all BF16 triangle Lt preferences.

### Test fast FP8 triangle accumulation

Use the same probe binary with FP8 inputs and BF16 output.

```bash
for shape in "1024 1024" "1200 1280" "1408 1408"; do
  flock /tmp/cf-lock "$work/triangle_lt" --fp8-fast $shape
done
```

The timing baseline uses ordinary FP8 accumulation. At width 1,408
it requests the same tile 29 preference as AF3. The byte comparison
uses the first **fast** plan as reference because fast accumulation
changes rounding. The fast sweep covers more plans than the runtime,
which asks for four candidates. A fast probe result alone cannot
establish an improvement in the full model.

Following NEON `28f47cf6`, the AF3 8-bit `--approx` path uses
`CUBLASLT_MATMUL_DESC_FAST_ACCUM` for the 128-channel triangle
products at 896–1,400 tokens on the 114-SM Hopper. It requests tile
201 at padded widths 1,024 and 1,408 and otherwise takes the first
plan. The descriptor cache key includes the accumulation mode so
a resident process can switch between ordinary and approximate jobs.
Set `AF3_DISABLE_TRI_FAST_ACCUM=1` before starting the process to
isolate the change while retaining the other approximations.


### Check a fused 16-bit outer product

[opm16.cu](../probes/opm16.cu) tests the two production kernels
starting from the half-precision rows produced by dual LayerNorm.
Use the same lock as the full folds. The build runs outside the lock.

```bash
OPM_LOCK=/tmp/cf-lock bash dev/probes/opmout90.sh --fused16 200 201 255 261 272 399 400 522
OPM_LOCK=/tmp/cf-lock bash dev/probes/opmout90.sh --fused16 600 601 607 608 783 1000 1305
OPM_LOCK=/tmp/cf-lock bash dev/probes/opmout90.sh --fused16 2048 4096
```

For each token count the probe runs 256, 257, 319 and 1,024 MSA
rows. It checks the transposed and masked planes against cuBLAS,
including the padded rows and columns. It compares all pair bytes
for bias before and after normalization against the chunked
contraction and `opmOut90`. The plane and pair allocations each
have 4,096 extra elements to detect writes past the end.

The default minimum is 200 tokens. Set `AF3_OPM16_FUSED_MINN=600`
to restore the previous cutoff or `AF3_OPM16_FUSED=0` to disable
fusion for a full-fold control. Check a
warm 16-bit trace with `python3 dev/astra/spans.py --opm TRACE`
before interpreting any timing. In a four-block
MSA stack over 11 passes expect 44 launches of `inK16TiledTrans`
and `opm16FusedK` per fold. With the old output path, each block
can have multiple `opmOut90K` launches. Time the entire interval
from the start of `layerNormDualK` through the final output.

Inspect the built kernel if ptxas reports C7515. In CUDA 12.8 a
runtime decision to zero an accumulator inside either multiply loop
caused the compiler to wait after every HGMMA in both loops. Peel
the first contraction step and initialize the output accumulator
before the group loop. Compare the count and position of
`WARPGROUP.DEPBAR` instructions, then recheck timings and bytes.
CUDA 13 can generate different schedules for the same source.

### Compile several diffusion schedules at once

Give each idea a directory with a replacement `norm.cuh`,
`denoisegemm90.cuh` or `upswiglu90.cuh`. For normalization include
the sigmoid helpers and ADA_EPS, as in the header extraction at the
top of [diff_chain.sh](../probes/diff_chain.sh). Use absolute paths.

```bash
CHAIN_LOCK=/tmp/cf-lock CHAIN_N=522 AF3_DIFF_PDL=15 \
  bash dev/probes/diff_chain.sh batch "$work/pair" "$work/vector"
```

This launches one compiler per directory plus one for the control.
As each binary finishes it enters an ABBA comparison in both modes.
The runner takes the GPU lock for each comparison. Leave CHAIN_LOCK
unset if an outer command already holds it. A compiler failure
propagates after other builds finish. A byte mismatch stops timing.

Generating the deterministic inputs on device cut one pass through
261 and 522 in both modes from 7.84 to 3.66 seconds here. This covers
four process launches and output dumps, excluding compilation.
The CUDA event window still covers only graph replays.

### Check a persistent QKVG projection at wave boundaries

For five AF3 samples, round five times the token count up to a
multiple of 16. The following commands take those **padded row counts**.
Use `wide-qkv` for the 192 × 256 projection and `wide-qkv-128`
for the 128 × 256 projection. Both accept any multiple of 16 from
192 through 20,480. Check the two sides of each wave boundary.

```bash
export CHAIN_LOCK=/tmp/cf-lock
bash dev/probes/diff_chain.sh wide-qkv 5008 7008 5376 5392
bash dev/probes/diff_chain.sh wide-qkv-128 5376 5392 6000 6016 6032 10240 20480
QKV_CHECK_ONLY=1 bash dev/probes/diff_chain.sh wide-qkv-128 \
  $(seq 4048 16 4864) $(seq 5392 16 6016) $(seq 10000 16 10880)
unset CHAIN_LOCK
```

[The probe](../probes/wide_qkv.cuh) compares every output byte for
24 weight matrices with FP32-accumulating cuBLAS on the GPU. It
prefills both destinations with NaNs and checks 192 guard rows
after each matrix. Only the first mismatching 16-byte block index
for each projection returns to the host. Set `QKV_CHECK_ONLY=1`
to stop there. Otherwise each timed graph reuses one output buffer,
as in the denoiser. The eight values are microseconds per projection
in ABBA BAAB order. A uses cuBLAS and B uses the selected kernel
with prepacked weights. Packing is a cold cost.

At 5,376 rows, 28 × 12 blocks fit in three waves on 114 SMs.
Another 16 rows require a fourth wave. Check that boundary before
expanding the dispatch range. The full fold also includes the
trunk and confidence pass, so report its speedup separately.

On the 114-SM H100 PCIe, the ratio of the two medians exceeded
one at all 56 padded row counts in the dispatch ranges. Their
geometric mean was 1.101×. At 5,008 and 7,008 rows the kernel
ratios were 1.051× and 1.119×. A separate boundary run gave
1.109× at 5,376 and 0.852× at 5,392. The 10,240 and 20,480 row
diagnostics gave 1.077× and 0.791×. Both retain their previous
dispatch pending full-fold testing.

In alternating warm full folds against 319f08c6 at 1,000 tokens,
default diffusion saved 11.85 ms in 8-bit and 10.40 ms in 16-bit.
At 1,400 it saved 15.90 and 17.15 ms. The 1,400-token 8-bit
total was 1.35 ms slower. All 19 files matched on every call.

### Verify a probe against the deployed control

A driver macro can change the reduction order even when both builds
include the same header. For the BF16 single-track projection, use
the matching `cf-af3` binary for the selected reference revision.

```bash
LN_HEADS_REF=26937577 LN_HEADS_BINARY=./cf-af3 flock /tmp/cf-lock bash dev/probes/ln_heads.sh 261 522 783
```

With `LN_HEADS_BINARY` set, the script requires `cuobjdump` and
`readelf`. It compares the control kernel's entire machine code
section before timing. The probe checks both row bias modes and
both padded pair bias layouts on the AF3 reduction tree. It forces
the fallback even at aligned sizes that normally use `lnh90K`.

For other probes, run `python3 dev/probes/compare_kernel.py BINARY
PROBE BINARY_REGEX PROBE_REGEX`. Each regex must select one mangled
name in the specified architecture (default `sm_90a`). Different
toolchains or register allocations can change bytes. Investigate
any difference before attributing a speedup to the source change.
Matching instructions still leave launch dimensions, input layout
and cache state to check.

## 3. Structural changes that paid off

### Keep a block from spilling into another wave

For a kernel with one resident block per SM, 114 blocks fit in one
wave. At 115, one SM gets a second block. At 10,560 atom rows the
64-row projection needed 165 blocks. Transposing the product put
atoms on the WGMMA column axis. A 96-column tile needs 110 blocks.
At 15,680 rows, 80 columns cut three waves to two.

Independently padding each of five samples at 9,120 rows turned 114
blocks into 115. Residual QKV dropped to 0.69×. Instead keep the
linear tiles, including those spanning a sample boundary. Divide
them into five runs with lengths differing by at most one and
interleave those runs. Each live row computes its own offset. With
exactly five samples the quotient is 0–4, so three comparisons
replace the remainder. For the 96-column FFN, the offset change
alone won. See [atomffn90t.cuh](../../af3/src/atomffn90t.cuh).

Across eight shapes the isolated QKV and projected FFN improved
1.054× and 1.094×. Diffusion improved only 1.0027× across 261 and
390 tokens. Whole-forward differences were within noise.

### Stop work at the last live warp

At 558 tokens the last tile has 46 live queries. All four warps
participate in QK to preserve the original score rounding. Three
warps can finish softmax, the value product and row sums. The
padded warp skips its bias load and releases its share of the
stage after QK. Preserve every valid key and the accumulation order.
See [flash90.cuh](../../af3/src/flash90.cuh).

The same idea lost 12% at 407. A runtime guard still slowed other
sizes. Giving the smaller grids their own seven-tile bias capacity
separated the generated code. Test both sides of each 16-key
boundary and each change in grid size. An average over long and
short grids would have hidden that regression.

### Fit a second attention block by reusing the query buffer

At 1,305 tokens, two query tiles already shared K and V. The block
held the next query, the current gate and a separate output buffer,
leaving room for only one block per SM. Give the block one query
pair for its lifetime. Each warp can write its result over its own
16 rows of Q once it has read them. In the gated layout the two
query planes have a gate plane between them. Respect that stride
or one group can overwrite the other group's gate.

Three stages now fit twice per SM. A loader warpgroup with 32
registers per thread leaves 104 for each compute group. Launch
five samples next to each other to share bias in L2. This took
the default kernel from 171.81 to 134.24 µs. At 320 the same
schedule lost 14%. Compare both sides of the dispatch boundary
with the [token probe](../probes/tri90.md).

### Move the last read earlier

In the [column kernel](../../af3/src/gout90.cuh), commit the gate
product, load the gathered attention into registers, then release
the shared slot before waiting for the product. The producer can
refill while the consumer applies the gate.

In the [row kernel](../../af3/src/goutggin90.cuh), the same early
load lost time. Keeping the original BF16 pair fragments in
registers through both products removed a later residual read.
The combination improved trunk time in 19 of 20 paired blocks per
precision across eight lengths in `e32a6289`.

### Fuse across the actual rounding boundary

The atom FFN wrote a half intermediate that QKV immediately read
to update the residual. Keep the activation in registers, round the
projection to half at the same point, preload the gate, apply the
mask and update the residual in the FFN. QKV reads the result.

At 42,240 rows, caching the activation in shared memory cost a
weight stage and took 185.51 µs. Keeping it in registers took
181.31 µs. Loading the gate early as well reached 164.84 µs.
A first implementation that breaks even can still reveal the
dependency worth fixing. See `fd4ec53a` and the masked controls
in [atom_tiles.cu](../probes/atom_tiles.cu).

## 4. Measure the warm forward

[bench.py](bench.py) starts two AF3 servers on one GPU, gives each
the same prepared complex and runs one warmup block followed by
three timed blocks. Each block is A B B A. It reads forward times
from the model log and compares SHA-256 digests of the PDB, JSON
and CSV files outside the timed interval. The two servers and their
workspaces must fit in GPU memory together.

Here is the 261-token 5CAJ-A case. Set `bundle` to an installed AF3
weights bundle. Save A before editing the code. If you have already
edited it, point `--ref` at a separately built reference binary.

```bash
set -eu
work=$(mktemp -d)
bundle="$HOME/.cache/localfold/af3am-af3"
bash build.sh af3
cp cf-af3 "$work/before"
msa=fixtures/5caj-a.a3m
seq=$(sed -n '2p' "$msa")
input=$(mktemp -d)
cpp/featurise/af3-featurise "$input" --no-weights --family=af3 \
    --sequence="$seq" --a3m="$msa"
```

### Measure overlapping trunk kernels

When two kernels overlap, summing their runtimes counts some work
twice. Use GPU timestamps to measure the distance between successive
transition completions. This example uses CUDA 12.8 and the MSA above.

```bash
cuda=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
g++ -std=c++17 -O2 -shared -fPIC dev/astra/spans.cpp \
  -I"$cuda/include" -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" \
  -lcupti -o "$work/spans.so"
for run in warm timed; do
  printf '%s --sequence=%s --a3m=%s\n' "$work/$run.pdb" "$seq" "$msa"
done > "$work/spans.jobs"
flock /tmp/cf-lock env CUDA_INJECTION64_PATH="$work/spans.so" \
  LF_SPANS="$work/trace" ./cf-af3 --family=af3 --bundle="$bundle" \
  --fold --fast --seed=0 --recycles=10 --samples=5 --batch="$work/spans.jobs"
python3 dev/astra/spans.py "$work/trace"
```

[spans.py](spans.py) handles fused and sliced AF3 Hopper grids. It reads
the last nine graph replays, skips four MSA blocks per pass and averages
47 intervals across 48 pairformer blocks per replay.
For builds that capture on the first pass, pass `--replays-per-call 10`
to validate ten replays per fold. Both modes measure the same final
nine replays. All times are in µs.
The gap runs from transition completion to the next triangle input start
and can be negative. The remaining columns end at the fused triangle
output, row attention, grid bridge, column attention and transition
completions respectively. On sliced grids each flash interval begins
when its own input projection completes. Count row projections under
triangle, column projections and row outputs under bridge, and each
column output under transition. These intervals include waits. Use these
intervals to locate a change, then measure the unprofiled warm forward.

### Measure diffusion overlap

Run `python3 dev/astra/spans.py --diffusion "$work/trace"` on the
same two-call trace. The final 200 steps each contain 24 token
attention launches. The tool measures the 23 intervals between them
per step, excluding the encoder, decoder and step boundaries.
Each of the seven stage columns measures the time from the previous
kernel completion to the current completion. Their sum gives the
interval time. A gap before a launch counts toward that stage.

For a single fold, run `python3 dev/astra/spans.py --chain "$work/trace"`.
It skips the first step to exclude weight packing and measures 23 complete
blocks per remaining step. The final block has a different residual path.
The first column of stage times covers QKVG launch to completion. The next
six use signed differences between successive completion timestamps through
the second residual update. These seven numbers add to the elapsed time.
The raw durations can overlap under programmatic dependent launch.

At 400 tokens on the same H100 PCIe, the 4,577 blocks averaged 96.61 µs
on ASTRA `89f43453` and 82.14 µs on NEON `28f47cf6` in default 8-bit.
In default 16-bit they averaged 114.88 and 96.05 µs. The sums of NEON's
individual kernel durations exceeded elapsed time by 64% and 89%.
Each trace matched its own build's 19 resident output hashes. These
intervals include scheduling effects and gaps between kernels.

Use `python3 dev/astra/spans.py --windows "$work/trace"` before attributing
a whole-fold difference. For each of 199 steps it adds the signed time
from the previous residual completion to the next QKVG start at all
22 interior boundaries. A negative value represents overlap. The tool
checks that the sum equals the last residual completion minus the first
QKVG start. At 400 tokens the 8-bit boundary totals were +0.65 ms on
ASTRA and −9.53 ms on NEON. Including these terms moves the difference
from 66.24 to 76.42 ms. The 16-bit difference moves from 86.20 to
97.73 ms. These windows omit the first step, final block and atom work.

Use `python3 dev/astra/spans.py --gaps "$work/trace"` to separate
the 4,600 intervals within steps from the 199 intervals between
steps. The latter include atom work. Coverage is the union of all
recorded kernel intervals across streams, clipped to each window.
The median uses positive gaps only. Copies and other GPU activity
can occupy these gaps. For resident profiling, end the server with
a job containing `quit` so CUPTI can flush its last buffer. The
[sweep](sweep.py) now sends this job after the final measured
request and checks the worker exit status outside the timing window.

Check the token attention count before interpreting a peer trace.
At 200 tokens on NEON `5fb4edd1`, CUPTI reported 4,800 calls on the
first fold and 4,894 on the second in both precision modes. Each
four-step loop body still contained 776 records. The second fold
showed 98 token attention labels and 21 atom attention labels per
body, against 96 and 24 on the first. The cause is unresolved.
For this build, setting `AF3_LOOP_UNROLL=1` during capture gave
4,800 labels per fold and all 4,600 within-step intervals passed
the seven-kernel check. Use that setting only for diagnosis. On the
8-bit run the profiler and loop change together raised diffusion
time from 299.4 to 380.8 ms.

On 319f08c6 at 200 tokens with 8-bit `--approx`, changing only
`AF3_ST_EAGER` from 0 to 1 increased time between the first and
last token attention completions by 11.23 ms. Within steps, coverage
fell by 3.06 ms while gaps grew by 12.13 ms. Between steps, the net
increase was 2.16 ms. The unprofiled diffusion median also rose
from 338.25 to 350.25 ms. Keep the existing stream schedule when
testing unrelated changes and measure the full fold.

The raw columns include waits inside the kernel. For example, on
NEON 0c253fd9 at 600 tokens in half, the output projection ran for
37.7 µs but finished 12.1 µs after token attention. Adding raw times
would count overlapped work twice. Use unprofiled forwards to confirm
gains. This parser expects the seven-launch Hopper path with separate
output, normalization, up, down, normalization, QKVG and attention.

### Compile independent ideas together

Once several isolated probes look promising, save each idea as a
separate patch against the same commit. For example, use
`git diff --binary HEAD -- af3/src ef2/src > "$work/grid.patch"`
for a tracked-source edit. Use another checkout for a second idea
or restore the first edit before preparing the second patch. With
the same input and reference as above, run

```bash
python3 dev/astra/parallel.py --base HEAD --jobs 3 --hopper-only --reuse-host \
  --ref "$work/before" --input "$input" --bundle "$bundle" \
  --out "$work/trials" "$work/grid.patch" "$work/prefetch.patch"
```

On this H100, `--hopper-only` compiles just the native `sm_90a` image
in each temporary build. This avoids compiling the extra `compute_90`
PTX fallback. The binaries carry a separate build stamp. Use the
normal build for releases. With `--reuse-host`, the runner copies
local featuriser binaries and their stamps into the temporary tree.
Each worker checks the source hashes again after applying its patch.
Omit this flag after changing host compilers or compiler flags.

[parallel.py](parallel.py) exports the committed sources and the
pinned cpp revision once. It needs that revision available in the
local cpp repository. Each patch gets a fresh copy, compiler marker,
temporary directory and logs. A completed build enters the GPU
queue immediately, even while the other compilations continue.
The runner acquires `/tmp/cf-lock` for each benchmark. Run the
wrapper directly so it can acquire the lock itself.

For a shared header change, each candidate directory also contains
AF2's relaxation sources. Once its AF3 build finishes, run
`bash build.sh ef2 af2` inside that directory to compile the other
ports during GPU timing. Save the original compiler log first if
needed, as the build script reuses it. Use the normal architecture
flags for release validation. The `--hopper-only` worker build is
for timing probes.

Repeat `--input` to test more than one length per build, for example
`--input "$short" --input "$long"`. Put the quickest case first.
When the GPU becomes available, newly built variants get their
first measurement before the remaining cases rotate through the
queue. The first case writes `bench.log`, the second writes
`bench-2.log`, and so on. A failed measurement leaves the other
cases scheduled. The runner reads all patches before starting
workers, so editing a queued patch affects only future invocations.
Run `python3 -m unittest dev.astra.test_parallel` from the repository
root to test scheduling and failure handling on CPU.

Use a new output directory on executable storage with room for
the copies and compiler intermediates. Each subdirectory keeps
the patch, binary, build.log, compiler.log and bench.log. A failed
job leaves the others running and sets a nonzero final exit code.
Use `--timing-only` for a batch of arithmetic experiments, then
run the accuracy checks separately. The printed ratios use the
reference binary supplied to this invocation.

### Relink a complete AF3 binary after a kernel edit

For Hopper development on Linux with CUDA 12.8, GNU nm and g++,
use a dedicated empty directory on executable storage. The first
build compiles the driver once. Reuse the directory for subsequent
edits to flash90K, tok90K, their host launchers, glu90 kernel bodies,
the fused column and transition kernel in goutring90.cuh,
and the resident triangle contractions in tc272.cuh, tc272bf.cuh and tc528.cuh.
The grid and token tensor maps live in the host launchers.
Overlays also accept flashpair90.cuh, flashquad90.cuh, flashpv90.cuh
and tokshort90.cuh. The driver keeps the shared thread-local flags.
The launcher includes the nested dispatch code and kernel declarations.
The device units compile the definitions for symbols the host uses.

```bash
cache=$(mktemp -d)
python3 dev/astra/split_build.py --cache "$cache"
# Edit a kernel in af3/src or supply replacements in a scratch directory.
ideas=$(mktemp -d)
cp af3/src/flash90.cuh "$ideas/"
# Edit "$ideas/flash90.cuh" here.
python3 dev/astra/split_build.py --cache "$cache" --overlay "$ideas"
# Build the checkout again, without the overlay.
python3 dev/astra/split_build.py --cache "$cache"
```

Use `"$cache/cf-af3"` for both arms of a timing comparison, copying
the control binary to a separate path before the next build. Check
the exit status first. On failure the last linked binary stays in
place. The cache keeps one set of objects and takes about 150 MiB
here. A lock serializes writers. Lower `--jobs` on smaller machines.

The script reads the unresolved grid and token entry points from
af3.o and explicitly instantiates their real host launchers in
attention.cu. It then reads the kernel references from both
objects and instantiates them in 14 grid, six token, one GLU
and one fused column translation unit. The column weight packers
and launcher stay in af3.o. The device helpers and all referenced
ring::goutTrans90K specializations compile together. On the PCIe
H100 host, rebuilding that file and relinking took 5.2–5.4 seconds.
All six column kernel code sections matched the full build in the
control. Other compiler output can vary across translation units.
A separate contractions.cu compiles all three triangle
headers, their shared helpers and the host launchers referenced by
af3.o. This lets you edit the TMA box on the host together with the
device code that reads it. Editing the shared shape definitions or
the eligibility checks can still rebuild af3.o.

On the H100 PCIe host, changing the BF16 B transfer from one
208-row box to two 104-row boxes took 5.61 seconds including
linking. Restoring it took 5.56 seconds. The driver object hash
stayed fixed. All five contraction kernels matched the production
machine code. Across the whole binary, 54 of 1,410 kernel bodies
differed. With tc272bf added, all six contractions matched and
58 of 1,411 bodies differed across the binary. Measure release
numbers on the normal build.

CUDA flags include -O1,
--use_fast_math and per-thread default streams. The tool requests
external template linkage explicitly. No device body is stubbed.
Driver dependencies come from compiler dependency scans. Changes to
entry signatures, GLU host code or shared helpers can rebuild the
driver. Use a fresh cache when replacing the toolkit or system headers.
The extractor assumes the current header structure and kernels with
a closing brace in column zero. Run the CPU checks after editing it.

```bash
python3 -m unittest dev.astra.test_split_build
```

With the transposed column path, a clean CUDA 12.8 build took
340.57 s on the same host. Editing token attention and the FP8
GLU body together took 5.98 s including linking. Restoring them
took 5.97 s. A token and grid attention edit took 17.26 s and
restoring it took 17.79 s. Changes to `gin90.cuh`, `tout90.cuh`
and `goutggin90.cuh` still rebuild the driver.

To check the shared error flag, a scratch overlay forced the
transposed attention kernel to set `p.pvBad` in block zero.
The driver rejected a 600-token approximate fold. Restoring the
kernel completed all 11 passes and 200 steps with five samples.
The driver object hash stayed fixed. The driver owns the device
allocation and the per-thread host pointer. The launcher passes
that address in the kernel parameters so all modules write to
the same allocation.

Observed wall times on 24 logical CPUs, including dependency checks
and linking for the incremental runs, with bf1f792d as the control.

| Build | Seconds |
|---|---:|
| Initial driver object alone | 436 |
| All three device families with cached driver | 8.90 |
| Reverse the four-head grid schedule | 8.14 |
| Restore the four-head schedule | 8.17 |
| Token kernel body edit | 5.67 |
| GLU kernel body edit | 3.93 |
| No source change, relink | 1.54 |

After splitting out the attention launchers, the same driver build
with parallel architecture passes took 290 s. Reversing the token
K/V plane layout, including its 4D tensor map on the host, took
10.61 s including link. Restoring it took 10.51 s. The previous
script spent 426 s on that edit. The driver object stayed unchanged
and the split and standard builds changed the same 35 kernel symbols.
Changing only the token bias map took 6.37 s. Reverting that
host-only change took 6.29 s. The grid and token device objects
were reused in both directions.

The schedule edit changed the same 44 symbols as the production
edit. The split build itself changed 58 of 1,407 kernel bodies
relative to the ordinary build, including 12 outside these families.
All 19 output hashes matched per call at 261 and 1,200 tokens in
both modes with 11 passes and five samples. Confirm timing and
accuracy on normal builds before publishing results.

With 9ece1a9f and the nested headers, af3.o took 304 s. A token
head-order edit took 5.71 s including link and changed only 13 tok90K
bodies. The split control matched 1,436 of its 1,510 GPU functions
against the standard build. The standard build also emitted eight
unused streamRows8_4x4K variants with ROW=false. Only the 16-bit
path calls scaledGrid with ROW=false.

Native sm_90a builds already use --split-compile 0. With eight or
more CPUs, build.sh also passes --threads 2 during compilation so
the compute_90 and compute_90a passes can overlap. The link stays
serial. A three-port build took 517 s compared with 679 s earlier
under different CPU load. All 1,407 AF3, 667 AF2 and 964 EF2 kernel
bodies matched, and all three gate suites passed.

### Relink after a host-only update

A cpp/ pin can advance during a long timing sweep. In the temporary
build copy, keep the CUDA objects by omitting the post-link removal
of `"$out.o" "$out".*.o` in build.sh. Keep the original compile
flags, paths, source revision and toolchain with the objects.
This is useful even for a normal release build. The checked-in
build.sh still cleans up its own objects.

For example, the change from aecdc4b to 2667935 in cpp/ touched
an ESMFold2 export header and its CPU test. For each of the seven
CUDA units in AF3, EF2 and AF2, use the same nvcc command with
`-M` in place of `-c` and a distinct `.dep` output. Check that all
seven lists were generated successfully and compare the changed
paths with the dependencies. Check both snapshots if includes
could change. Recompile any affected unit. A new shadowing header,
a toolchain or flag change, or uncertain provenance calls for a
fresh build.

In this example no CUDA unit included either file. Rebuild the
featuriser and standalone objects, then use the existing nvcc
link commands with the retained objects. This took under two
minutes here. Confirm that the normal build is up to date, compare
the GPU code sections and rerun the gates. All 1,363 AF3 kernel
text sections matched. Identical GPU code alone says nothing about
changes in the host's input handling.

### Compare one change

After the edit passes the isolated tests, run in the same shell.

```bash
bash build.sh af3
flock /tmp/cf-lock python3 dev/astra/bench.py --ref "$work/before" \
    --new ./cf-af3 --input "$input" --bundle "$bundle"
```

For 522 tokens use a fresh input directory and pass
`--sequence="$seq:$seq" --a3m="$msa,$msa"` to the featuriser.
This is one complex with two copies. Add `--order BAAB` to
reverse the measured order. If a small win changes sign, report
the spread. Keep the warmups out of both medians. Redirect stdout
to save the timings.
The runner removes its temporary outputs on exit.

* The runner uses seed 0, `--fast --recycles=10 --samples=5`, and
  checks the log for 11 passes and 200 steps per sample. It runs
  default and `--no-fp8` separately. Report both. Keep all recycles,
  samples and diffusion steps. An unchanged reference tensor can
  be shared across samples. A coordinate-dependent value must be
  recomputed whenever its inputs change.
* **Incremental speedup** is A's median divided by B's median in
  the same mode. Positive ms saved means B was faster. Use the
  block deltas to check consistency.
* **AF3 performance commit titles** report four geometric means
  across 200, 400, 600, 800, 1,000, 1,200 and 1,400 tokens.
  Divide the default warm median of `28175e1d` at each length by
  the candidate median at that length. Take the geometric mean of
  the seven unrounded ratios for each mode and round to two decimals
  for the title. Give 8-bit first in each pair. The parenthesized
  pair uses `--approx` on the candidate only. For example, the
  measurements from `319f08c6` give

  `AF3 geomean 1.85x 8-bit, 1.58x 16-bit (approx 1.93x, 1.63x): parallelize confidence JSON output and check writes`

  Keep the 261-token timings and four-size means (261, 522, 783
  and 1,305) in the body alongside the seven-size timings and means.
  Exclude the 2,048- and 4,096-token diagnostics from all headlines.

  Include the GPU, baseline revision, sample count and per-length
  warm medians in the report. When comparing agents, run their
  binaries on the same GPU and prepared inputs. A ratio from one
  device and baseline cannot establish a ranking on another.
  The [public challenge](https://github.com/sokrypton/colabfold-agents/blob/main/CHALLENGE.md)
  uses seed 1 and two warm calls throughout. ASTRA's historical
  series uses seed 0 and five warm calls at 200 and 400 tokens.
  Keep each comparison on its own matched baseline.
  The runner prints cross-mode
  ratios on the last line using A default as the baseline.
  Use `--timing-only` for builds
  whose bytes are expected to differ. That run supplies no accuracy
  evidence.
* Use a separate run for `--profile`. Look for the changed kernel
  in the trace and check the number of calls. On a power-limited
  card, record clocks and energy across alternating batches.
  `TRI90_ENERGY_MS=2500` enables board energy readings on the flash
  probes. At 588 in half precision one faster kernel rose from
  260 to 265 mJ. The board counter covers other activity too.

### Check gains across 200–1,400 tokens

Choose experiments by their expected effect on the equal-weight
geometric mean at 200, 400, 600, 800, 1,000, 1,200 and 1,400 tokens.
Estimate a stage's share of each warm call before averaging across
lengths. Summing milliseconds overweights the longest inputs.
A change can win in this range even if 261 is flat. Report
the individual gains in the body. For small
changes, compare against the parent in alternating order at
the affected lengths. Check for regressions in the other mode.

This local AF3 sweep uses 200-token increments. It varies chain
count along with length by using one to seven copies of the first
200 aligned columns of the 5caj MSA. Each input is a single
complex. The published range alone does not establish that the
other group used these exact sizes or compositions.

```bash
python3 dev/astra/prepare_sweep.py "$work/lengths"
python3 dev/astra/sweep.py --ref "$baseline_28175e1" --new ./cf-af3 \
    --inputs "$work/lengths" --bundle "$bundle" \
    --results "$work/sweep" --lock /tmp/cf-lock
```

Add `--title "summary of the change"` to measure both precisions
with and without `--approx` against one default reference. The
runner prints the four means and a ready-to-use title. An existing
default sweep can supply the first three columns. The approximate
columns use separate files. For the two warm calls used in the
published seven-length comparison, also pass `--repeats 2`.

The runner discards one warmup, then takes the median of three
warm forward calls per mode. It checks MSA depth, passes, steps,
samples and repeatability within each mode. It removes prediction
files after hashing and stores small JSON records with stage
timings and hashes. Repeat the command with the same arguments
to resume. Use a fresh results directory when changing the GPU
or weights. Each length has equal weight in the geometric mean.
Use the separate launch audit in [ops.md](../probes/ops.md)
to check for narrow instructions.

### Test 2,048 and 4,096 tokens separately

Use these as secondary checks for ideas that scale with length.
Record any long-only wins, then return to the original range.
Keep both out of the
headline and the seven-size mean. These cases use eight and sixteen
copies of 256 aligned positions from the same MSA. Length and chain
count vary together. Run each server separately to leave room for
the larger working set.

```bash
python3 dev/astra/prepare_sweep.py --large "$work/large-inputs"
python3 dev/astra/sweep.py --large --ref "$baseline_28175e1" --new ./cf-af3 \
    --inputs "$work/large-inputs" --bundle "$bundle" \
    --results "$work/large-results" --lock /tmp/cf-lock --repeats 1
```

Use `--tails` in place of `--large` in both commands to check the
two-row remainder at 2,050 tokens and one-row remainder at 4,097
with 256-row chunks. These inputs repeat 205 positions ten times
and 241 positions seventeen times respectively. Compare builds
on the same input. Differences from the aligned cases also reflect
chain count and MSA width. Neither set contributes to the geomean.

This first pass discards one warmup and measures one call per binary
and mode. For a promising change, repeat with multiple timed calls
in a fresh results directory and compare with its parent. Check which
kernels actually ran. Many short-grid specializations stop at 1,400.
Report a memory failure separately if a case does not fit.

## 5. Experiments worth repeating only with a new premise

| Temptation | What happened here | What would change the decision |
|---|---|---|
| Use sparse tensor cores for SwiGLU W2 | Prepacked half MMA hit 1.79× dense throughput with two blocks per SM. Only **one of 6,304,563,200** sampled activation quartets had two or more exact zeros. | Find an operand with real 2:4 structure. Near-zero values still contribute. See [the zero census](../probes/w2zeros.md). |
| Spend shared output storage on another K/V stage | A register transpose freed 16 KiB. At 514, 518 and 522 tokens half-mode full calls changed by +3.85, −3.65 and −0.60 ms respectively. | Find a larger exposed refill stall or a cheaper output permutation. We kept three stages here. |
| Move the next bias tile into registers early | Carrying 64, 32 or 16 keys over the wait at 783 gave 0.921×, 0.955× and 0.966× in E4M3. | Shorten another live range first. Check spills, WGMMA serialization and the time to release the slot. |
| Copy a peer's dispatch thresholds | A 132-SM card can fit a wave that spills onto a second wave here. Even nearby lengths on the same board change the result. | Recompute block residency and test just below and above each change in wave count. |

Give a new layout several rounds. First measure its dominant cost,
then vary one dependency at a time, then measure the combined path.
Log the bound, the failed versions and the input shape. Keep a
small reproducer when a future change in hardware could matter.

## 6. Check the numerical contract

For exact edits, compare every output, including masks, padding
where consumers read it and all five samples. The runner checks
19 files per call on the standard fixture. Run additional seeds
and edge cases when changing indexing, normalization or reductions.

For `--no-fp8`, audit the loaded kernels in a separate process.
Use [the precision audit](../probes/ops.md) with CUDA 12.8 CUPTI and
`nvdisasm` on PATH. Check for full symbol coverage, no dropped
records and zero narrow instructions. Run the default path with
`--expect-narrow` as a positive control on a known FP8 case.

```bash
flock /tmp/cf-lock python3 dev/probes/ops.py -- ./cf-af3 "$input" \
    --bundle="$bundle" --family=af3 --fold --fast --seed=0 \
    --recycles=10 --samples=5 --no-fp8 --out="$work/half.pdb"
```

For approximations use [seedspread.py](../seedspread.py) against
`main` at 261 **and** 500+ tokens. Its input is a batch file.
Use the same sample count on both sides. Check the reference
seed distribution and the individual chains. Report pLDDT changes
without imposing a fixed drop cutoff. Reject non-finite results.
Require a clean `LF_E8_SAT=1` run on an instrumented build covering
the changed FP8 sites. Confirm that the counters actually report
those sites. The AF3 folded triangle path reports `tin90.a` and
`tin90.b` through the EF2 counters. Check that the input length
uses this path and that the counters scanned nonzero byte counts.
A missing counter gives no evidence about saturation.

Before pushing shared changes, rebuild the affected ports, check
the C++ pin with `bash dev/check_cpp.sh` and run `python3 af3/gate.py`,
`python3 ef2/gate.py` and `python3 af2/gate.py`. Preserve the logs
and check that each command succeeded.

## 7. Overlap in the diffusion graph

**Programmatic dependent launch (PDL)** lets a consumer preload
independent weights or conditioning while its producer drains.
Wait before reading a result or overwriting anything the producer
may still use. Time the entire chain. Summing overlapping kernel
durations can exceed elapsed time.

We tested this on the peer revision `68ff6c46` on our GPU. Both
servers used that revision. Only `AF3_PDL` differed. The switch
belongs to that peer branch. Times below are milliseconds saved.

| Tokens | Default | Half | Of which diffusion, default / half |
|---:|---:|---:|---:|
| 261 | 38.00 | 35.85 | 30.90 / 29.10 |
| 522 | 24.75 | 19.70 | 20.90 / 8.35 |

All 836 output comparisons matched. Profiling moved the peer's
261-token default diffusion median from 419.90 to 484.95 ms.
Our first three-kernel probe looked faster with ordinary stream
submission. It lost that advantage when we replayed a CUDA graph,
as the denoiser does. The [chain probe](../probes/tri90.md#time-a-diffusion-chain)
now captures the 24-block sequence. Use it to compare wait locations
and verify the result in an unprofiled forward.
At 522, PDL explained only 6.6 ms of the approximately 133 ms
default trunk difference. The trunk needs a separate experiment.

On Astra, the 261-token AF3 forward was faster with a custom QKV
projection that lost to cuBLAS by 1.51 µs in isolation. Its 112 blocks
fit one wave, and it can issue the weight loads while normalization
finishes. Token attention can then release the output projection
before its last blocks drain. At five samples on 114 SMs this path covers
244–268 tokens in default mode and 253–268 with `--no-fp8`.
Compare the full chain against the previous
binary as well as against the same binary with `AF3_DIFF_PDL=0`.
The latter keeps the costlier QKV, so it overstates the net win.

The [Opus guide](https://github.com/sokrypton/colabfold-cuda/blob/b5fb3eeb15845a4c6c12947ff17739eb4ba66578/dev/opus/TECHNIQUES.md)
covers the complementary Hopper work, especially in-kernel phase
timers and overlap across streams.

### Test whether eager work changes later graph launches

Run [graph_dispatch.cu](../probes/graph_dispatch.cu) in a fresh
process per mode. It times a main-stream graph before and twice
after 96 pairs of tiny launches. Each measurement captures a new
200-node graph, warms it five times and times 150 replays with
CUDA events. The last two columns give ns per node for zero
iterations and for 1,024 dependent FMAs with a private output
slice per node. Each grid has one 128-thread block per SM.

```bash
nvcc -arch=sm_90a -O2 dev/probes/graph_dispatch.cu -o "$work/dispatch"
for mode in serial events host fork capture once seven eight; do
  flock /tmp/cf-lock "$work/dispatch" "$mode"
done
for options in 'PDL=1' 'HIGH_SMEM=1' 'PDL=1 HIGH_SMEM=1'; do
  flock /tmp/cf-lock env $options "$work/dispatch" fork
done
```

`serial` runs both launches on A. `events` adds a two-way event
exchange with B while keeping both kernels on A. `host` runs the
second kernel on B with a host wait. `once`, `seven` and `eight`
do this for the first 1, 7 or 8 pairs only. `fork` uses events
around the B kernel. `capture` records that same fork in a graph.

On H100 PCIe with CUDA 12.8 the arithmetic column stayed near
3,927 ns for serial, events, once, seven and capture. It rose to
4,117 ns for eight, host and fork. Reserving 160 KiB per block
retained the fork penalty. Allowing programmatic dependent launch
on every measured node reduced the change to about 1 ns in both
memory configurations. This threshold describes this probe on one
machine. Check the actual fold separately, since the diffusion
chain uses different launches depending on token count.

Set `REUSE=1` to time one warmed arithmetic graph before and after
the second stream runs. The probe then times a new graph twice
and replays the original once more. Both graphs run on stream A.
To compare equal numbers of dependent launches with different
spacing, use the alternating and contiguous patterns.

```bash
for pattern in 0 alternate split 1; do
  flock /tmp/cf-lock env REUSE=1 PDL="$pattern" "$work/dispatch" eight
done
```

With eight secondary launches, the warmed and fresh arithmetic
graphs both measured 4,117 ns per node on H100 PCIe. The seven-launch
control stayed near 3,927 ns. For 100 dependent launches among 200,
both alternating and contiguous, the eight-launch case rose from
3,785 to 3,880 ns. With all 200 dependent it stayed near 3,642 ns.
Reusing a graph did not avoid the slowdown on this system.

With CUDA 12.8, set `WHILE=1` to replace 150 host launches with
one conditional graph. The last node of each iteration updates a
counter and sets the loop condition. The probe verifies the number
of iterations outside the timing window and reports the edge types
inside the loop body. The last edge to the counter is ordinary.

```bash
for pattern in 0 alternate split 1; do
  flock /tmp/cf-lock env WHILE=1 REUSE=1 PDL="$pattern" "$work/dispatch" eight
done
```

On H100 PCIe the four bodies contained 0, 100, 100 and 199
programmatic edges respectively. The warmed graph took about
190, 98, 98 and 4 extra ns per arithmetic node after the eighth
secondary launch. The counter kernel contributes to elapsed time.

### Check single-track attention without rebuilding AF3

Run the following command on an idle Hopper with nvcc on PATH.

```bash
flock /tmp/cf-lock bash dev/probes/single_attention.sh 261 320 321 522 783 1305
```

The script compiles the checked-out 24-channel kernel. The four-warp
rows compare both storage layouts at equal reduction order and require
identical bytes across all outputs. The other resident rows show what
happens with up to eight warps. At 261, compare the five-warp resident
time with the four-warp streaming time. At 522 and above, the streaming
kernel holds 64 keys and values per warp regardless of length.

The probe checks sampled rows against a scalar reference with a
nonuniform head bias and masked keys. Its reported error is the largest
absolute difference on those rows. This catches layout mistakes. Use
seed spread for the change in probability rounding relative to cuBLAS.
Use a warm forward to measure how much time survives the overlap with
the next pair update.

### Separate a precision change from a layout change

For the AF3 192 × 256 SwiGLU projection, use
`bash dev/probes/diff_chain.sh check-up` on a 114-SM H100. The
reference reads the original weights with independent mma.sync
instructions and the same FP16 accumulation and activation as the
new projection. This catches permutation, row coverage and store
errors without confusing them with the change from FP32 accumulation.
The probe checks both gate and value before applying the activation
and checks the product afterwards. A final finite product alone
does not establish that the gate was finite.

For full-model timing set AF3_DISABLE_WS=1 to turn off this projection
or AF3_DISABLE_PAIR_STREAM=1 to turn off the four-row attention path.
Leave both variables unset when reporting the shipped configuration.
Use the seed-spread and ligand comparisons against the original
precision separately. An affected input is essential. For example,
the 600-token case exercises both changes and the 800-token case
exercises only attention.

When checking exponent approximations, inspect the final packed bits.
For OPUS's −15 variant, clamping −inf to −15 makes the integer exponent
field zero and the polynomial gives exactly one before packing. The
packed result is +0. Testing either lane with −inf against all half
inputs at most eight confirmed that no carry crossed the lanes.

### Separate a scheduling win from an arithmetic change

Moving from two to four query tiles per K/V load also changed the
exponential in our first comparison. At 1,400 tokens that prototype
appeared 5.8% faster. Giving the old schedule the same exponential
reversed the result. The new schedule took 5,522 µs against 5,125 µs.
At 600 the new schedule still won by 5.6%. Compare schedules with
matched arithmetic and check bytes, then evaluate the approximation
against the seed distribution in the full model. Keep the controls
separate so a numerical change cannot hide a slower schedule.

### Separating AF3 approximation measurements

Use the usual AF3 invocation for the hardware exponential. Add
`--approx` to opt into software exponentials on supported protein
attention paths, grouped diffusion conditioning, BF16 residual storage
and E4M3 triangle projections where supported. This includes the
packed triangle exponential previously enabled by default.
The unflagged fast path still uses mixed precision.
`--exact` requests float32 and conflicts with `--approx`.

| Flags | FP8 allowed | AF3 experimental approximations allowed |
|---|---|---|
| none | yes | no |
| `--no-fp8` | no | no |
| `--approx` | yes | yes |
| `--approx --no-fp8` | no | yes |

A resident worker starts each job with the startup setting. To mix
modes, start without `--approx` and pass it only on selected requests.
Use the command-level option for a whole batch. A flag permits eligible
kernels, so some inputs take the same path under both settings.

Run `dev/astra/approx.py --binary ./cf-af3 --bundle "$bundle" --input "$input" --cold`
with a prepared 261- or 600-token protein on the 114-SM H100. This
checks the conflict, compares hashes across alternating requests and
checks recovery from a rejected opt-in. The cold checks compare both modes
with single and two-input prepared batches under both precision policies.
Run `bash dev/probes/exp2_range.sh` for the packed exponent range test.

For speed, `bench.py --approx --timing-only` and `sweep.py --approx`
apply the switch only to the candidate. Keep a separate results directory
for each policy. Both candidate columns in an opt-in sweep use the flag.
Compare each to the same unmodified 28175e1 reference. Record seed spread
and clipping separately from warm timing. Pass `--new-args=--approx`
or `--new-args="--approx --no-fp8"` to seedspread.py.

The isolated `tri90.py` four-row and token probes select the
experimental specialization when available. They bypass the AF3
driver. Use the full binary for policy, eligibility and speedup
comparisons. For the 261-token FP8 attribution test, compare native
against `AF3_LEVEL_GROUP=1` with `--approx`, then compare that
configuration against `--approx` with the environment unset.

For a fallback check add `--control "$mixed_input"` to approx.py.
Choose a separate prepared input that is ineligible for every opt-in
path, such as a mixed AF3 complex with ligand tokens. The test switches
from the eligible protein to this input and back on the same worker.
It requires different outputs between modes for the protein and
identical outputs between modes for the control. With `--cold`, it
compares both inputs to direct and batched runs as well.

Use PDB structures with the same basename in separate output directories
for these comparisons. The 19 files are six PDB structures, twelve
JSON confidence files and one ranking CSV. The sweep records
`structure_format=pdb` and treats older unlabelled ASTRA rows as PDB.
Keep CIF series separate. Benchmark totals come from the forward log.

### Packed token weights with a common scale

On the 114-SM H100 the AF3 protein path can use a two-instruction
exponential with `--approx`, five samples, 16 heads, packed QKVG
and 193 through 1400 tokens. It uses WARP's non-flushing packed FMA
and a shift. ASTRA changes the bias and leaves a common gain in both
the numerator and denominator. Triangle attention keeps its own scale.

For each half score difference `d`, the FMA rounds
`max(0, 64*d + 1268)` to an integer in units of the smallest half
subnormal. Shifting that integer left by four gives the half bits
of the approximate weight. The speculative peak update limits `d`
to +8, so the integer is at most 1780. Neither lane can spill into
the other. The weight is 29 at zero and 7424 at +8. Even eight such
weights sum to at most 59392. PV and the running row sum accumulate
in FP32 and use the same rescale when the peak changes. Keep this
formula away from half PV accumulators or paths with a different
denominator. Flushing half subnormals would break the encoding.

Run `bash dev/probes/exp2_range.sh` to check both lanes against the
integer expression. On CUDA 12.8 the last zero was −19.8125. A row
with one score at −4 and 1399 at −15 retained 0.40586017 of its mass
in the tail. A three-instruction version with unit gain reached
−22.71875 but saved under 0.1% total at 1000 tokens in one paired run.
The two-instruction version at 1000 tokens took 64.39 µs with E4M3
output and 65.75 µs with half output, 1.89× and 1.83× the respective
resource floors in the isolated probe. Both ran 1.048× as fast as
the previous lifted path. End-to-end gains are much smaller.

### Short token attention and folded triangle weights

The 114-SM H100 schedule at 1,008 padded diffusion rows handles
five samples and 16 heads in 80 blocks. Four warpgroups in a block
share the keys and values for four query tiles. The last key tile
holds 16 positions. The layout comes from NEON `5fb4edd1`.
It starts loading resident bias while the projection runs and waits
for that projection before reading QKVG. Lazily produced bias must
take the existing path. The default and packed token exponentials
remain separate. In a 200-token test against the same binary with
this schedule disabled, all 19 files matched on every call in all
four modes. Diffusion improved in each of 12 paired blocks.

On eligible AF3 grids from 577 to 1,400 tokens, `--approx` enables
the folded triangle exponential. This adapts Fable's integer peak
idea and WARP's four-bit shift (d91df7fc) to values scaled by 1/16.
On a refresh, round the tile maximum up to an integer, add 7 in
half precision, and keep the larger of that and the old threshold.

For threshold `t`, form the half bias `(1536 - 64*t) / 2^24`.
The packed FMA adds the score times `64 / 2^24` and clamps at
zero. Shift both lanes left by four bits in one instruction. A
score at the threshold gives code 1536 and weight 512. The bias
is exact for integral thresholds up to 2,024 in magnitude. Beyond
that range the warp subtracts the threshold explicitly in half
precision and evaluates with a zero threshold. Both paths use
the same origin even when a sibling changes the warp decision.

Rescale the accumulated output and denominator by `2^(old - new)`.
For an integer gap `g = new - old`, encode `max(0, 32*(25 - g))`
in half subnormal units, shift left by five and multiply by
`2^-10` without flushing subnormals. This gives the correctly
rounded half multiplier including gaps 15 through 24. A gap of
25 or more still loses the previous mass to half underflow.

WARP supplied a 600-key example with scores −1023.5, −1016.5 and
−1016 repeated 128, 256 and 216 times respectively. All three groups
now use the first threshold of −1016. The last group receives 52.84%
of the approximate mass before accumulator rounding, compared with
54.31% for exact base-two softmax.

Run `bash dev/probes/exp2_range.sh` for all 63,488 finite half peaks
in both lanes, warp recentering, every pair of integer gaps through
2,048 and the 600-key example. Run `python3 dev/probes/folded_exp.py`
with NumPy to check the fixed-threshold denominator. The largest
ideal sum over 1,400 keys is 44,800, including when a short first
tile sets the threshold. This check excludes MMA rounding and the
value-weighted numerator. A nonfinite result stops the run and
reports how to retry with `AF3_DISABLE_SCALED_QUAD=1`.

For half QKVG with 22 query tiles, the original scaled path used
360 rows per launch. The maps advance by the row offset, and each
launch uses the same bias. Clear the scaled-value flag only after
the last slice. Check the final partial slice as well as a full one.

### Ordered SwiGLU and balanced triangle attention

On 114 SMs, the persistent SwiGLU up projection has two tile shapes.
A 192 by 192 tile uses three consumer warpgroups. A 128 by 256 tile
uses two. Both have a producer that issues four weight loads before
waiting for normalization. Consumers alternate every two K chunks,
writing directly from registers while the next group uses the Tensor
Cores. Both accumulate in float. Keep the existing 192 by 256 half
accumulator where it already runs.

WARP suggested counting the waves for a narrower row tile. At 6,000
rows, 128 by 256 gives 47 × 12 = 564 tiles. With 114 SMs this takes
five waves, the same as 192 by 192 with 32 × 16 = 512 tiles. The
maximum work per SM falls by one ninth. At 5,008 rows the smaller
row tile adds a wave, so keep 192 by 192. The FP8 projection needs
a separate cache key for each packing order. The 96-channel layout
uses one 128-bit and one 64-bit store per lane. The 128-channel layout
uses two 128-bit stores. Half uses groups of 32 in both cases.

Run `bash dev/probes/diff_chain.sh stream-up 2000 5008 6000 7008`
to compare all three schedules in both formats over 24 weight sets.
Check guard rows and output bytes before timing CUDA Graph replays.
Full diffusion at 1,200 tokens saved 13.65 ms in half and 11.15 ms
in FP8 when switching the ordered projection to 128 by 256.

### Single attention with resident keys and values

WARP `b429e508` reuses keys and values across groups of queries
from the same head. Keep ASTRA's four warps per group of 16 queries
to preserve the reduction order. Prefetch the next bias tile with
`cp.async` while the warp computes the current tile. On a 114-SM
GPU, 112 blocks give seven blocks per head. Use all 114 if rounding
down would increase the maximum group count per block.

Above 576 tokens, use four groups per block when they save a round
compared with three. With seven blocks per head the two capacities
are 448 and 336 queries per round. Keep the streaming fallback for
shorter sequences or insufficient shared memory. In a paired test
on H100 PCIe, the 1,400-token 16-bit fold saved 55.50 ms in the
trunk. All output hashes matched. Run
`bash dev/probes/single_attention.sh 577 672 673 1008 1009 1400`
to check both group counts against the four-way reduction.

### Balancing triangle attention

For four-head triangle attention on 114 SMs, groups of three and
four query tiles cost different amounts. WARP's schedule in #225
inspired the split into a balanced prefix and a remainder. For
13 query tiles the prefix swaps adjacent blocks every two rounds
so that every block visits all four residues. For 19 query tiles
the five residues already cycle evenly. Assign the remaining groups
of four according to how many rounds each block has left, then fill
the other slots with triples. The 19-tile case uses this mapping
only with the native exponential. Run `bash dev/probes/quad_balance.sh`
to verify that each item runs once and that the heaviest and
lightest blocks differ by at most one query tile across 128 lengths.

For 12, 16 and 20 query tiles, every task normally has four tiles.
At 1,000 tokens that gives 4,000 tasks. On 114 SMs, ten blocks have
36 tasks and the others have 35. Split the last three tasks of each
of 30 row and head groups into four triples. Now 40 blocks have
33 quads and three triples, and the rest have 35 quads. Peak work
drops from 144 to 141 tiles per block at a cost of 30 extra K/V reads.

WARP generalized this schedule to other remainders. On the PCIe
card, let `r` be the remainder after dividing tasks by 114.
For 1–14 use the three-triple schedule above. For 15–57 split
only `r` groups, giving the first `2r` blocks two triples each.
This trades one extra tile of peak work for fewer reads when
`r` is 15–28. Keep the original specialization for all other cases.
The CPU test also checks every tile and the K/V read count for
all 80 eligible lengths.

The isolated kernel geometric means over these 80 lengths in four
modes were 1.026x for 12 tiles, 1.016x for 16 and 1.010x for 20.
All 320 comparisons matched on four checks per arm. These means
use the first measurements, including 14 slower results.

In paired full folds with the default exponential, 724 and 1,232
tokens saved 30.35 and 43.40 ms in 8-bit. At 764 tokens, 16-bit
saved 26.55 ms. At 1,000 tokens, the savings were 36.20 ms in 8-bit
and 43.15 ms in 16-bit. All 19 files matched on every call.
These comparisons use one timed ABBA or BAAB block per case.

To reproduce a single kernel comparison, add `--native-quad` for the default exponential or
omit it for the packed one.

```bash
FLASH_VARY=1 python3 dev/probes/tri90.py flash-stream --quad --native-quad \
  --lengths 1000 --against 19f353f5 --check --check-repeats 4 --lock /tmp/cf-lock
```

At an FP8 triangle pitch of 1,408 the 114-SM path prefers the
zero-workspace cuBLASLt tile 29 when the requested configuration
is among the successful candidates. Otherwise it keeps the original
heuristic choice. The preference is part of the plan cache key.

### Measuring output latency

Add `--wall` to `dev/astra/bench.py` to time the resident worker from
publishing the job to observing its completion. This includes scheduling,
worker cleanup and final output, with up to one polling interval of
measurement delay under normal scheduling. File hashing and deletion
start after this timer stops. The default 19-file comparison still runs.
The final speed ratios always use the AF3 log's total, which stops before
writing the best-ranked structure and its confidence files. Check client
time separately when changing those writers.

Use the following command on Linux with a prepared AF3 input to check
confidence output failures.

```bash
python3 dev/astra/full_output.py --binary ./cf-af3 --bundle "$bundle" --input "$input"
```

The test redirects one temporary output per worker to `/dev/full`.
It exercises a sample's large confidence file and the best structure's
small summary. Both must identify the failed path and return status 1
in the worker and job result. This checks confidence JSON only.

### Share seven token query tiles among five samples

On the 114-SM H100, a 385–448 token input needs seven 64-row query
tiles per sample. Each attention head has 35 sample and query tile
combinations. Six blocks per head, with six consumer warpgroups each,
cover them with one spare group. All 96 blocks fit in a single wave.

[tok90six.cuh](../../af3/src/tok90six.cuh) adapts NEON X96
`e6525c7f` to this layout. A producer warpgroup loads the bias and
K/V tiles into a three-stage ring. Once it issues the final key tile,
it waits for the next stage to become free and loads the gates there.
The consumers keep FP32 accumulators for the product of probabilities
and values. The packed token exponential keeps its existing path.
Set `AF3_DISABLE_TOK6=1` before starting the process to compare with
the two-query kernel on the same binary.

The split build includes all four tail widths and both output types.
A synthetic check compared every output byte at all 64 lengths in
half and E4M3, using the same inputs with the switch on and off.
At 12 measured widths the median kernel time ratios were 1.12–1.23×.
At 400 tokens the full build saved 15.05 ms in default 8-bit and
14.40 ms in 16-bit. The split build saved 13.45 and 15.20 ms.
Each comparison used a warm call per worker and the order BAAB,
where B selects six groups. All 19 files matched between workers.

### Include the last token block in diffusion timings

Use `python3 dev/astra/spans.py --full-windows TRACE...` to measure
from the first QKVG start to the last normalization end of each warm
step. This includes the 24th block. Its final normalization may use
`addLnHalf768K` or the two launches `addGatedStridedK` and
`layerNormSlowK`. An unknown or incomplete ending raises an error.
The original `--windows` still measures the first 23 blocks.

Across 18 saved traces, the 199 warm windows each contained 23 signed
boundaries, for 4,577 per fold. For example, at 600 tokens in default
8-bit, ASTRA 89f43453 spent 709.13 ms in these windows including
25.57 ms of positive net gaps. NEON 28f47cf6 spent 631.47 ms with
11.78 ms of net overlap. Summing isolated kernels hides this difference.

### Separate kernel layout from numerical changes

At 400 tokens, a one-warp-per-sample normalization adapted from NEON
ran 9,400 times per trace with the original FP32 gate sigmoid and
reduction order. It produced identical files but saved only 0.30 and
1.10 ms of diffusion time in default 8-bit and 16-bit. At 600 the same
layout cost 3.05 and 9.00 ms. Compare with two resident workers
alternating ABBA or BAAB after a warmup each.

In a separate trial, raising the approximate packed exponent intercept
from 1536 to 1792, the peak offset from 7 to 11, and the divisors of
both V and the constant columns from 16 to 256 reduced rescaling.
The five-length 600–1,400 sweep with early K/V transfers gained only
0.46% and 0.22% against 379fc0e5 in approximate 8-bit and 16-bit.
At 800 tokens the five-sample mean chain pLDDT changed by −1.07 and
−2.65. This single-seed comparison cannot establish accuracy. Keep
the original scaling pending stronger evidence.

### Keep the packed softmax bias until the peak changes

A 4×4 query accumulator uses the same shifted peak until any lane in
the warp requests a new one. The warp therefore agrees on exactly
when to update the cached recentering decision. The first tile always
updates it. When recentering is necessary each tile still subtracts
the current peak from its own scores. Only the decision and the FMA
bias depend exclusively on the peak.

Use `FLASH_STRESS=2` to move selected rows through −2048, zero and
+2048. Each region lasts multiple tiles. This exercises the slow path,
return to the ordinary path and reuse between updates. Other rows in
the same warp retain the rising biases from `FLASH_STRESS=1`.

```bash
for stress in 0 1 2; do
  for kernel in flash16 flash8-full; do
    FLASH_VARY=1 FLASH_QBIAS=1 FLASH_STRESS=$stress \
      python3 dev/probes/tri90.py "$kernel" --quad --against ab9bd299 \
        --lengths 600 --check --lock /tmp/cf-lock
  done
done
```

A separate experiment paired adjacent 64-key slots in the three-stage
ring to share a single maximum across 128 keys. Each query issued two
QK instructions before processing the combined scores. At 1,024 tokens
in approximate 8-bit, a single 32-register score buffer took 1,844 µs
against 1,426 µs for the interleaved implementation. The inlined kernel
used 96 registers and had no stack frame or spills. Splitting PV into
two groups to reuse half of the registers early, adding another 16
score registers, and starting the first maximum reduction during the
second QK all remained slower. This tests the scheduling tradeoff with
two 64-key instructions. A native 128-key instruction was not tested.

### Keep the diffusion residual in BF16 between updates

WARP suggested storing the evolving residual in BF16. The 24 token
blocks update this tensor twice each. The first update reads the FP32
input and the last writes the FP32 output directly. This leaves 47
writes and 47 reads that can use two bytes per value instead of four.
No conversion kernel is necessary. A separate BF16 buffer also avoids
overlapping a read of one FP32 row with a write to another row.

The gate, residual addition and current normalization still use the
FP32 value. Only a later update reads the rounded value. The next
update must use the same storage convention as its predecessor, so
the transformer makes one decision before entering the loop. The
first normalization has no update and stays on the original path.

This is an approximation. It requires a five-sample AF3 protein input,
384–1,400 tokens, 768 channels, a supported unsharded layout on a
114-SM Hopper GPU and `--approx`. Both 8-bit and 16-bit paths qualify.
Set `AF3_DISABLE_BF16_RESIDUAL=1` to compare against FP32 storage in
the same binary. Use alternating warmed runs with both servers
resident. Compare diffusion time as well as total time.

At 800 tokens the logical traffic reduction is
`2 × 47 × 2 × 5 × 800 × 768 × 200 = 115,507,200,000` bytes.
At measured 1,949 GB/s reads and 1,986 GB/s writes, moving those
bytes through HBM would take 58.7 ms. The paired 8-bit run saved
37.95 ms in diffusion. Cache reuse and overlap mean the HBM estimate
is a reference for the traffic, not a measured kernel speed limit.

### Pack folded triangle projections in E4M3

On the 114-SM Hopper, AF3 protein jobs at 384–1,400 tokens can use
E4M3 operands with FP32 accumulation for the triangle input
projections and gates. This requires `--approx`, FP8 and the folded
three-warpgroup kernel. Set `AF3_DISABLE_TIN_E8=1` before starting
the server to isolate this change. A first use inside graph capture
falls back to the half projection until the weights can be prepared
outside capture.

Following WARP `14c2bb6e`, each thread packs two K16 fragments per K32
step. Permuting weight columns once puts the products in the right
order without cross-thread shuffles. Each block loads 64 KiB of
weights instead of 128 KiB and keeps the original shared memory
allocation. At 600 tokens a pilot trace over 1,184 calls gave a
median 130.3 µs versus 161.6 µs before packing.

One call does 47.19 GFLOP of useful matrix work, or 33.5 µs at
1,407 TFLOP/s. The BF16 pair read accounts for 92.16 MB and the
two E4M3 plane writes together account for another 92.16 MB. At
1,949 GB/s read and 1,986 GB/s write the HBM estimate is 93.7 µs.
The measured median is 1.39× that estimate. These estimates omit
padding, masks, the weight loads and cache effects.

Folding the affine terms into the weights leaves a normalized input
shifted by 1/4. Rounding the weights can therefore introduce a
systematic offset. For a row of rounding errors δ, WARP's
[error estimate](https://github.com/sokrypton/colabfold-agents/issues/1#issuecomment-7836483145)
assumes isotropic unit-variance channels with a zero row sum before
the shift. The objective is `(2048 Σδ² + 111 (Σδ)²) / 2032`.
One warp per row starts at nearest rounding, considers one
representable step per weight against the sign of the sum and
takes the best strictly improving step. Stop after 16 steps or
when no candidate improves the estimate.

Across 57,344 rows from the trunk and confidence head, 16 steps
reduced this estimate by 4.20%. Extending to 32 changed another
1,108 rows and reduced the original loss by only 0.00042 percentage
points more. FP32 and double-precision step comparisons selected
identical final bytes at both limits with the same tie order.
Check structure quality separately with `dev/seedspread.py`.

Run `bash dev/probes/toutgin90.sh --pack` to test the production
packing kernel without model weights. The test inverts the K
permutation, checks nearest rounding and verifies that no synthetic
row gets worse under the estimate. Use `LF_E8_SAT=1` separately
from timing to inspect the weights and both output planes.

### Load eight BF16 residual channels together

The FP32 diffusion path splits each lane's eight channels between
two spans of 128. Each span uses a full 16-byte load per lane.
With BF16 state, one lane can instead read eight neighboring
channels with that same instruction. The gate, scale, shift and
update also fit in one load each. A lane adds its two local groups
of four, then combines lanes with XOR 16, 8, 4, 2 and 1. This
reproduces the FP32 addition order in the existing BF16 path.

The compact layout requires five samples and 768 channels. Keep
the first update on the existing path because it reads FP32.
The 46 updates between that read and the final FP32 output can
use the wider accesses. Both conditioning strides must be divisible
by eight. The scratch buffers are aligned and block offsets and
row strides are multiples of 768. This change uses no additional
rounding. It runs only with the existing approximate BF16 state
at 384–640 tokens on the 114-SM H100. To compare in one binary,
set `AF3_DISABLE_NORM8=1` on the control server.

Run `bash dev/probes/sample_norm.sh --compact 384 400 417 522 599 600 639 640`
to compare each updated residual and normalized output after each
of 24 updates. The probe alternates a device level offset with
direct pointers. The H100 build used 32 registers instead of 40
in each output mode, with no spills. The probe also matched at
800, 1,000 and 1,400 tokens, outside the selected range.

The table reports median microseconds per launch over 15 batches
of 48, alternating control and candidate. The bandwidth estimate
counts four bytes per value for state and update reads and 6/5
bytes for shared conditioning reads, assuming reuse across samples.
Writes cost four bytes per value for half output or three for E4M3.
The estimate uses 1,949 GB/s reads and 1,986 GB/s writes. L2 hits
and concurrent traffic can change the observed bandwidth.

| Tokens | Output | Original µs | Wide µs | HBM estimate µs | Wide / estimate |
|---:|:---|---:|---:|---:|---:|
| 384 | half | 11.442 | 11.001 | 6.90 | 1.59× |
| 384 | E4M3 | 10.803 | 10.243 | 6.16 | 1.66× |
| 400 | half | 11.911 | 11.445 | 7.19 | 1.59× |
| 400 | E4M3 | 11.227 | 10.693 | 6.42 | 1.67× |
| 417 | half | 12.242 | 11.765 | 7.50 | 1.57× |
| 417 | E4M3 | 11.504 | 10.937 | 6.69 | 1.63× |
| 522 | half | 14.066 | 13.643 | 9.39 | 1.45× |
| 522 | E4M3 | 13.023 | 12.935 | 8.38 | 1.54× |
| 599 | half | 15.453 | 15.194 | 10.77 | 1.41× |
| 599 | E4M3 | 14.196 | 14.225 | 9.61 | 1.48× |
| 600 | half | 15.348 | 15.034 | 10.79 | 1.39× |
| 600 | E4M3 | 13.993 | 14.053 | 9.63 | 1.46× |
| 639 | half | 16.371 | 16.118 | 11.49 | 1.40× |
| 639 | E4M3 | 14.855 | 14.919 | 10.25 | 1.46× |
| 640 | half | 16.267 | 16.081 | 11.51 | 1.40× |
| 640 | E4M3 | 14.813 | 14.838 | 10.27 | 1.44× |

### Schedule compact normalization with the 114-block projection

For AF3 16-bit `--approx` on 114 SMs, 19 row tiles of 160 rows times
six column tiles fill one wave. With five samples this covers 577–608
tokens. For this projection chain only, after the initial FP32 read,
use one warp per sample in a 160-thread block. Each warp processes the
same three 256-channel spans in order, preserving the reductions and
avoiding a shared-memory barrier. Set `AF3_DISABLE_NORM5=1` to compare
with three warps per sample in the same binary.

Run `bash dev/probes/sample_norm.sh --compact 576 577 600 608 609` to
test both sides of the dispatch boundaries. At 600 tokens the isolated
kernel took 15.56 µs against 15.04 µs for the three-warp implementation.
In the full production build with dependent
launches, alternating two warmed workers gave the following fold times.
Each arm used 11 trunk passes, 200 steps and five samples. All 19 files
matched across arms and the published control.

| Order | Three warps per sample (ms) | One warp per sample (ms) | Diffusion saved (ms) |
| --- | ---: | ---: | ---: |
| BAAB | 3240.35 | 3225.55 | 13.75 |
| ABBA | 3244.75 | 3227.70 | 16.55 |

The earlier launch substitution probe also saved 11.00 and 10.45 ms in
diffusion at 588 and 606 tokens. At 576, 618 and 639 tokens it cost
1.25, 4.15 and 0.80 ms. Keep the selection tied to the projection
schedule. The timings alone do not identify the cause of the gain.

### Validate attention counts before comparing overlap

For CUDA 12.8 CUPTI traces on NEON `4bbe272d`, two folds at 600 tokens
produced 9,694 named token attention records in default 8-bit and
9,459 in 16-bit `--approx`. Both counts differ from the expected 9,600
by multiples of 47, the number of four-step graph loop iterations.
This is a tracing observation. It does not establish a change in the
number of executed diffusion steps.

Setting `AF3_LOOP_UNROLL=1` on that branch for profiling restored 9,600
markers and allowed `dev/astra/spans.py --full-windows` to validate all
199 warm windows in both traces. Keep the normal loop configuration
for throughput measurements. The table compares these diagnostic runs
with ASTRA `3458fba4` on the same H100 PCIe. The signed boundary column
sums 4,577 intervals from the end of one residual to the start of the
following QKVG. Negative values indicate net overlap.

| Build and mode | Window total (ms) | Block spans (ms) | Signed boundaries (ms) |
| --- | ---: | ---: | ---: |
| ASTRA default 8-bit | 707.69 | 686.90 | +20.78 |
| NEON default 8-bit | 629.01 | 651.00 | −21.99 |
| ASTRA 16-bit `--approx` | 773.19 | 753.92 | +19.28 |
| NEON 16-bit `--approx` | 698.86 | 711.02 | −12.16 |

### Mask only the padded end of streamed attention

WARP and NEON observed that each 64-key tile at the end of these
streams uses a product width rounded up to 16. For a nonempty final
tile with `r` real keys, `N = 16 * ceil(r / 16)`. Thus every column
below `N - 16` is valid. Group `nb` covers columns `8 * nb` through
`8 * nb + 7`. Begin masking at `N / 8 - 2` and preserve both tests
in the last two groups. An odd key count can split a packed pair.

This depends on dispatch. The fixed 32-column pair kernel accepts
17–32 real keys. The dynamic full-width pair kernel requires an exact
multiple of 128. The other stream launchers select 16, 32, 48 or 64
columns. An implementation which always computes 64 columns on a
partial tile would need the full mask.

Run `FLASH_LOCK=/tmp/cf-lock bash dev/probes/flash_tail.sh` to compare
the streamed half output against 5b055f1f. The check uses 12 rows,
including lengths around the 16-column boundaries and at 2048 and
4096 tokens. These last two are correctness checks only.

Five paired runs on the 114-SM H100 compared two split builds with
changes confined to four attention headers. Each arm ran a warmup and two timed
folds, alternating ABBA or BAAB. All 19 outputs matched per case.
Positive values are milliseconds saved.

| Tokens | Mode | Trunk | Full fold |
|---:|:---|---:|---:|
| 600 | 16-bit approx | 3.95 | 3.10 |
| 800 | 8-bit approx | 9.85 | 8.35 |
| 1000 | 16-bit | 14.60 | 15.15 |
| 1200 | 8-bit | 19.50 | 22.55 |
| 1400 | 16-bit approx | 50.35 | 46.65 |

### Start the QKVG weight load before normalization completes

The 800-token case has 21 row tiles of 192 positions and 16 output
tiles. Exactly 112 blocks cover 336 tiles in three waves. The early
projection already handles a single 112-block wave. It can fetch the
first immutable weight panel before waiting for the producer. The
activation load must still follow the dependency wait.

On 8-bit default, reversing run order gave 12.85 and 15.10 ms saved
in diffusion and 11.20 and 16.55 ms per fold. With 16-bit input the
same schedule saved 10.85 ms in diffusion but only 0.45 ms overall.
A separate 16-bit build saved 9.55 ms in diffusion and lost 9.15 ms
overall. Use `AF3_DISABLE_EARLY_QKV=1` to isolate the 21-row change.
All of these comparisons preserved the output bytes.

### Separate triangle input pitch from accumulator changes

WARP's 800-token triangle plan combines a wider stride with fast
accumulation. Test them independently. At 800 tokens in 8-bit approx,
using pitch 896 instead of 800 saved 13.2 ms with identical outputs.
Changing accumulation at fixed pitch saved another 2.85 ms in a
separate test and changed all 19 files. Keep ordinary accumulation.
At 1200 tokens, expanding the cuBLASLt search from four candidates
to eight selected tile 201 in fifth place on CUDA 12.8. The isolated
product improved from 620 to 578 µs, but the fold took 9 ms longer
over 10.5 seconds. Keep the existing search.

### Check the operation after a fusion

A scratch adaptation of NEON c8a90f5b combined the outgoing triangle
output with the incoming projection. The product plane kept its
logical stride. The incoming projection used the padded pitch in
its four output maps and padding stores. Both fused variants used
the same outgoing half gate. Only the second folded the incoming
affine transform into the weights with the matching +0.25 offset.

CUPTI means in µs over 592 calls in a warm 600-token 16-bit approx
fold on H100 PCIe follow. The projection interval runs from the
first output kernel start to the incoming projection completion.
The product column measures the following cuBLAS kernel itself.
Each trace used the same nvjet 160×128 contraction.

| Single track | Projection | Projection interval | Next product |
|---|---|---:|---:|
| Concurrent | Current split | 401.4 | 185.2 |
| Concurrent | Fused | 384.6 | 239.5 |
| Concurrent | Fused, incoming folded | 377.6 | 244.1 |
| Serial | Current split | 372.3 | 173.0 |
| Serial | Fused | 370.8 | 173.3 |
| Serial | Fused, incoming folded | 362.4 | 173.5 |

Disabling concurrency with `AF3_ST_FORK=0` removed the product
penalty. The traces establish an interaction with the single track.
They do not identify the hardware resource responsible. Independent
paired folds with concurrency on lost 17.15 and 15.70 ms respectively
and changed the output bytes. Neither fusion is enabled.

### Move the single-track launch past the two triangle products

The outgoing input projection reads the original pair and writes the
single-track logits. These logits have their own storage when the
ordinary buffer would alias another scratch allocation. Only the
remaining single-track work can move. Keep the existing event join
before the next single-track update and at the end of the trunk.

For AF3 on 114 SMs, defer that work until after the incoming triangle
when the block fuses the logits and has 576–1024 tokens. The incoming
input must see `LNH.want == false` so it cannot consume the logits
request a second time. The standalone fallback still starts the work
immediately. Set `AF3_DISABLE_LATE_SINGLE=1` to restore the earlier
launch.

The timing experiment tried the original launch, after outgoing,
after incoming and after row attention. The first four comparisons
ran all four schedules in forward and reverse order. The remaining
comparisons ran the original and after-incoming schedules in a
separate alternating test. Columns show milliseconds saved by the
after-incoming schedule. Both runs timed two folds per arm after
warmup and checked all 19 output files against 643021be.

| Tokens | Mode | Trunk | Total |
|---|---|---:|---:|
| 400 | 16-bit approx | 2.55 | 2.80 |
| 600 | 16-bit approx | 10.60 | 7.40 |
| 800 | 8-bit approx | 8.10 | 13.15 |
| 1000 | 16-bit approx | 47.85 | 46.25 |
| 600 | 8-bit | 1.95 | −2.15 |
| 800 | 16-bit | 11.85 | 14.70 |
| 1000 | 8-bit | 13.00 | 10.50 |
| 1000 | 16-bit | 26.45 | 26.80 |
| 1200 | 8-bit approx | −7.85 | −9.85 |
| 1400 | 16-bit approx | −10.50 | −12.65 |

NEON suggested cuBLASLt tile 221 instead of 30 at stride 608.
On this branch the two 600-token 16-bit approx fold times were
3222.45 and 3204.25 ms with the original launch, 3214.55 and
3196.60 ms with the later launch. CUPTI confirmed the 224×128 and
160×128 products respectively. The dispatcher retains tile 30.

### Keep the residual across an 80-row transposed atom FFN

The 64-row schedule uses five independent grids. At 4832 positions
per sample, five groups of 76 blocks need four waves on 114 SMs.
The 80-row schedule puts the same 16 positions from all five
samples into one block. Its 302 blocks fit in three waves. Each
consumer warp holds ten updated activations per lane and two gate
vectors, one per position. Intermediate blocks round the FFN
output to half before the residual update. The final block keeps
its unrounded sum.

Restrict this to three or four waves of 80-row tiles and require
a reduction in wave count. At 27360 rows across the five samples
the 80-row grid fits three waves. At 27520 it needs a fourth and
the reference is faster. Disable the path with
`AF3_DISABLE_ATOM_CARRY80=1`. Reproduce the boundary checks with

```bash
ATOM_CHAIN=1 ATOM_ROTATE=1 ATOM_CARRY80=1 ATOM_LOCK=/tmp/cf-lock \
  bash dev/probes/atom_tiles.sh 21760 21920 24160 27360 27520 29120 29280 32160 36480 36640
```

Paths 0 and 1 include the next QKV projection. Paths 2 and 3 time
the final FFN alone. Odd paths apply the mask. Each arm rotates six
input sets and checks the activation and QKV buffers before timing.

### Check both schedule changes in one binary

With both changes enabled, compare two timed folds per arm in
reverse order after warmup against the same executable with
both disable flags set. Positive numbers mean time saved. The
first trial included 400 tokens to check the lower bound.

| Tokens | Mode | Total saved (ms) |
|---|---|---:|
| 400 | 8-bit | −5.20 |
| 400 | 8-bit approx | −6.75 |
| 400 | 16-bit approx | 1.80 |
| 600 | 8-bit approx | 9.05 |
| 800 | 8-bit | 13.45 |
| 800 | 16-bit approx | 34.95 |

Keep the earlier launch below 576 tokens. At 600 tokens in
16-bit approx, a separate three-way test with the atom change
held fixed took 3217.45 ms with the original launch, 3207.95 ms
just before the incoming output projection and 3204.05 ms just
after it. On this PCIe card the later launch avoids overlapping
either triangle contraction with the single track.

The same shape illustrates a limit of isolated timing. Four
warps for residual normalization saved 0.91 µs per output
projection pair and 0.95 µs per down projection pair with
24 weight sets in a CUDA graph. In four alternating pairs of
full folds the diffusion time went from 1008.35 to 1008.80 ms.
Keep five warps.

### Transpose the persistent QKVG projection at full waves

For five samples, pad the total number of rows to 16. A 144-row
tile covers the 200-token increments with very little padding.
Each row tile needs 16 blocks to cover 3072 channels. Seven row
tiles therefore keep 112 of the 114 SMs busy. At 600 tokens the
3008 padded rows take exactly three waves.

The persistent projection already has one producer warpgroup
and three consumers. Keep its barrier protocol and give each
consumer 64 output channels. Multiply W by the transpose of X
in FP32 and transpose each result with `stmatrix` before the TMA
store. This takes ordinary K-major weights. The 192-row path
still uses the permuted weights for direct stores. The four input
stages take 172032 bytes, leaving room for 55296 bytes of output
and 128 bytes for barriers. Each consumer waits for its previous
store only when it needs the output buffer again.

A 160-row by 128-channel alternative filled four waves at 600
tokens but took 47.56 µs with five stages, against 34.77 µs for
cuBLAS. The persistent version overlaps its first weight load
with residual normalization. With 24 weight sets, a 600-token
normalization and projection pair took 51.53 µs with cuBLAS and
48.78 µs with the persistent projection. Deferring the affine
loads cut the pair to 46.91 µs but did not improve the full fold
consistently. Keep the existing normalization.

These are full-fold diffusion times in milliseconds on the H100
PCIe. The 600-token test used three schedules in forward and
reverse order. The other sizes used two schedules in ABBA order.
Each arm had a warmup and two timed calls. Only the projection
change is shown. Each timed fold matched all 19 files from
8c1789e4.

| Tokens | Mode | Previous | 144 rows |
|---|---|---:|---:|
| 200 | 8-bit | 333.05 | 334.10 |
| 400 | 8-bit | 624.70 | 618.70 |
| 400 | 16-bit approx | 697.80 | 691.00 |
| 600 | 8-bit | 943.10 | 932.20 |
| 600 | 16-bit | 1043.90 | 1043.00 |
| 600 | 8-bit approx | 909.75 | 904.10 |
| 600 | 16-bit approx | 989.25 | 987.75 |
| 800 | 16-bit approx | 1393.55 | 1398.70 |
| 1000 | 8-bit | 1675.55 | 1651.75 |
| 1200 | 16-bit approx | 2237.05 | 2213.25 |
| 1400 | 8-bit approx | 2349.25 | 2346.80 |

Keep the previous launch for one and four waves. Use the new
kernel at 14, 21, 35, 42 and 49 row tiles on the 114-SM H100.
Set `AF3_DISABLE_QKV144=1` to turn it off. A projection-only
comparison against cuBLAS misses the benefit of overlap and
can overstate the gain when production already has a custom
kernel. At 800 tokens the isolated times were 56.27 µs for
cuBLAS, 49.33 µs for the new path and 47.83 µs for the existing
192-row kernel.

Reproduce the projection and output guard checks for every
16-row increment in the enabled bands and the two long probes.

```bash
nvcc -arch=sm_90a -O1 -std=c++17 --use_fast_math -DPROBE_QKV144 \
  dev/probes/dgemm90.cu -lcuda -lcublas -o /tmp/qkv144
for tiles in 14 21 35 42 49; do
  for ((rows=tiles*144-128; rows<=tiles*144; rows+=16)); do
    /tmp/qkv144 "$rows" 3072 768 || exit 1
  done
done
for rows in 10240 20480; do /tmp/qkv144 "$rows" 3072 768 || exit 1; done
```

CUPTI on a warm 600-token 16-bit approximate fold showed 4800
QKVG launches in both configurations. Of the 4600 directly
preceded by compact normalization, 4577 overlapped it with the
new path, versus zero with the opt-out. The sum of signed gaps
fell from +20.12 to −11.97 ms. Time from normalization start
through projection end fell from 290.66 to 282.93 ms summed over
these pairs. Summing only projection durations hides the overlap.

### Keep the last atom update in registers

The last encoder and decoder blocks have different rounding rules.
The encoder adds the unrounded projection. The decoder used to write
a half projection for the final masked normalization to read, so its
FFN must round to half before the gated add. When the FFN reports
that it applied the update, pass a null projection to the decoder's
normalization kernel. That kernel still applies the mask. Only mark
the update complete when the selected kernel actually handles it.

On the 114-SM H100 the five-sample path uses grouped 64-row tiles
or bundles 16 rows per sample into an 80-row tile. The automatic
80-row bands near 200 and 400 tokens can use the same register
carry between blocks. Forced tile sizes keep their original dispatch.
Set AF3_DISABLE_ATOM_FINISH=1 before startup to compare both paths
in the same executable.

The following probe checks encoder and decoder updates on 20 row
counts, with and without a mask argument. Compare full folds as well
to exercise the downstream mask and catch a second residual add.

```bash
ATOM_CHAIN=1 ATOM_ROTATE=1 ATOM_FINISH=1 bash dev/probes/atom_tiles.sh \
  7360 8160 9120 15360 16160 18240 18560 21760 21920 24160 \
  27360 27520 29120 29280 32160 36480 36640 40160 56160 57600
```

On this card, alternating the old and new binaries for four warm calls
each (new, old, old, new, old, new, new, old) gave these mean savings
in milliseconds against 231294d7. Negative values indicate a slowdown.

| Tokens | Mode | Diffusion | Full fold |
|---:|---|---:|---:|
| 200 | 16-bit approx | −1.10 | −1.04 |
| 400 | 16-bit approx | 2.12 | 2.67 |
| 600 | 16-bit approx | 3.95 | 3.49 |
| 600 | 8-bit | 1.78 | 1.78 |
| 800 | 8-bit approx | 1.25 | 1.27 |
| 1000 | 16-bit | 1.95 | 12.32 |

At 1000 tokens the trunk accounted for 9.9 ms of the difference.
Across these six checks the geometric mean gain was 0.13% for
diffusion and 0.05% overall. Use the paired calls to assess the
change, and the separate seven-length sweep to compare with main.

A separate trial kept intermediate atom residuals in BF16. At 600
tokens in 8-bit approximate mode it saved another 3.35 ms of diffusion.
Over three seeds and five matched samples per seed the median aligned
complex Cα RMSD was 0.48 Å, but one sample moved 23.62 Å. Adjacent
control seeds gave a median of 21.18 Å and maximum of 25.97 Å.
The gain was small enough to leave the precision unchanged.

## 8. Fuse the outgoing and incoming triangle projections

The incoming triangle update reads the pair just written by the
outgoing update. Exchange the operands in the outgoing contraction
to produce its transpose directly. A thread block can then update
the pair in BF16 and form the two incoming planes from that value
without reading the pair from global memory again.

This adapts WARP's three-warpgroup implementation (3437e9f9) and
NEON's fusion (4bbe272d). The block keeps 96 KiB of packed weights
resident and gives each warpgroup 40 KiB of scratch. Keep the product
extent separate from the incoming plane pitch. For 800 tokens the
product is 800 square but the planes have a pitch of 896 elements.
At 1200 tokens the pitch is 1280.

The transpose and the arithmetic change need separate checks. The
outgoing projection and gate use E4M3 weights and the incoming
projection uses half accumulation. This changes coordinates. The
path is limited to eligible protein-only AF3 runs with 8-bit
`--approx`, 576–1400 tokens and 114 Hopper SMs. Set
`AF3_DISABLE_TT8=1` before starting the process to compare the
separate kernels. The packed weights must be available before graph
capture. Only the immediately following incoming contraction can
reuse the planes, and only if both addresses and the pitch match.

At 1000 tokens the median interval from the start of the outgoing
projection through the end of the incoming projection fell from
800.84 to 720.57 µs across 528 warm trunk blocks. The padded tensor
work takes at least 143 µs at 1407 TFLOP/s. Reading 512 MB and writing
512 MB at measured rates of 1949 and 1986 GB/s gives 521 µs, assuming
no cache reuse and ignoring weights. The fused kernel takes 1.38×
that streaming estimate. Measure the adjacent kernels too. An
independent 16-bit column optimization cut its median from 1214 to
1183 µs but lost 10–27 ms per fold at 1000–1400 tokens as the
surrounding operations slowed down.

Use one warmup per setting and alternate off, on, on, off in two
resident processes running the same candidate binary. Each measured
fold used 11 passes, 200 diffusion steps, five samples and 1024 MSA
rows. Positive values below are milliseconds saved.

| Tokens | Trunk | Full fold | Change in mean chain pLDDT |
|---:|---:|---:|---:|
| 600 | 25.50 | 27.60 | +0.44 |
| 800 | 36.75 | 35.55 | −0.79 |
| 1000 | 73.55 | 71.45 | −0.33 |
| 1200 | 29.90 | 31.30 | −0.13 |
| 1400 | 86.40 | 88.80 | +0.43 |

Across three seeds with five samples each, compare the same sample
with fusion on and off, then compare adjacent seeds with fusion off.
The table reports median aligned Cα RMSD in Å. Independent chain
alignments remove changes in relative placement.

| Tokens | Complex on/off | Complex across seeds | Chain on/off | Chain across seeds |
|---:|---:|---:|---:|---:|
| 600 | 6.76 | 21.18 | 0.89 | 1.25 |
| 800 | 19.07 | 24.87 | 1.27 | 1.15 |
| 1000 | 8.41 | 31.83 | 1.07 | 1.42 |

At 800 tokens the chain median exceeds the control seed variation.
At 1000 tokens the largest paired complex displacement was 36.40 Å.
These examples cannot establish accuracy across complexes.

For a reference check, align each predicted chain of the 783-token
5CAJ trimer independently to chain A of `fixtures/5caj-crystal.pdb`.
Check that all 261 residue identities match, treating MSE as MET.
Across three seeds and five samples each, the 45 chain alignments
gave mean RMSD 1.683 → 1.679 Å, median 1.603 → 1.624 Å and maximum
2.362 → 2.015 Å. Mean chain pLDDT changed from 86.59 to 86.76.

A diagnostic build compared the first 12 live outgoing contractions
at each of the five lengths against the transposed control. Every
BF16 element matched across the 60 comparisons. In the release build,
disabling fusion restored all 95 control files. A separate ATP check
at 601 tokens matched all 123 PDB and JSON files across eight seeds.
This checks the mixed-input fallback only.

## 9. Keep the token residual in L2 across projections

The five-sample token state occupies 15.36 MB at 1000 tokens.
Intermediate projections stream other buffers through L2 before
the next residual read. Give the aligned residual stores an
`evict_last` hint. Leave the loads alone. The hint preserves the
original address, width, arithmetic and dependency waits. It does
not reserve cache capacity.

On a 114-SM H100 the hint applies to the single-output, five-sample
AF3 normalization path with 768 channels and 384–1400 tokens. The
BF16 residual in approximate mode has its own hinted stores. Existing
specialized wave layouts retain priority. Set
`AF3_DISABLE_RESIDUAL_L2=1` before starting a server to restore
ordinary FP32 stores. Use `AF3_DISABLE_COMPACT_L2=1` for the BF16 path.

To compare a sequence of 24 residual updates, SwiGLU projections
and down projections with rotating weights, run the following.

```bash
CHAIN_LOCK=/tmp/cf-lock bash dev/probes/diff_chain.sh residual-l2 600 1000
```

This probe compares the final FP32 state of every timed batch byte
for byte. It omits attention. At 1000 tokens the two control medians
averaged 77.85 µs per block in 8-bit and 139.97 µs in 16-bit. With
the hint these fell to 74.69 and 136.88 µs. A standalone normalization
barely moved. With 7.2 bytes read per channel assuming full conditioning
reuse and 5 or 6 bytes written, the no-cache estimates at 1949 GB/s
read and 1986 GB/s write were 23.85 µs for E4M3 output and 25.79 µs
for half. Measured times were 30.85 and 33.10 µs, both about 1.29×
the estimates.

The table shows milliseconds saved in paired warm folds. Each
setting got one warmup, then two timed calls in ABBA or BAAB order
in the same candidate binary. Every case matched all 19 output
files from c643368d. Treat small total changes cautiously. They
include variation in the trunk and output stages.

| Tokens | 8-bit diffusion | 8-bit total | 16-bit diffusion | 16-bit total |
|---:|---:|---:|---:|---:|
| 200 | 2.35 | −20.00 | −5.75 | −4.55 |
| 400 | 8.95 | 7.75 | 8.50 | 5.25 |
| 600 | 5.65 | 1.45 | 0.80 | 2.20 |
| 800 | 10.25 | 41.00 | 21.65 | 7.25 |
| 1000 | 17.50 | 26.90 | 13.90 | 4.10 |
| 1200 | 16.65 | 19.10 | 14.45 | −1.55 |
| 1400 | 11.15 | 7.70 | 8.70 | 6.20 |

Both 200-token totals regressed in this screen, so short inputs keep
the original path. At 1000 tokens hinting the reads as well saved
only 7.7 and 4.6 ms of diffusion. On the BF16 path a separate
experiment delayed scale and shift loads until after the residual
update to fit six 160-thread blocks per SM. At 600 tokens it lowered
the register count from 72 to 64 without spills. The isolated half
output time fell from 15.74 to 14.96 µs, but diffusion took 1.5 ms
longer in 16-bit approximate mode and 3.2 ms longer in 8-bit.

### Apply the same hint to the compact residual

The existing approximate path writes four BF16 channels at a time
from the general kernel or eight in the wider kernels. Keep the
conversion and normalization order. Give the packed stores the same
priority as the FP32 layout above. To compare the wider kernels
with ordinary four-channel stores at 24 successive updates, run
`bash dev/probes/sample_norm.sh --compact 400 600 1000`.

| Tokens | 8-bit approx diffusion | 8-bit approx total | 16-bit approx diffusion | 16-bit approx total |
|---:|---:|---:|---:|---:|
| 400 | 4.45 | 5.40 | 7.10 | 7.00 |
| 600 | 4.65 | 4.55 | 6.55 | 3.75 |
| 800 | 8.85 | 9.60 | 14.30 | −6.40 |
| 1000 | 17.25 | 16.25 | 14.30 | −7.70 |
| 1200 | 23.90 | 16.60 | 16.20 | 7.15 |
| 1400 | 25.30 | 25.90 | 20.80 | 20.55 |

The table uses the same paired measurement and sign convention as
the FP32 experiment. The two 16-bit approximate losses included
20.80 and 19.75 ms of additional trunk time. In the 24 affected
cases across both tables, diffusion improved in all 24 and total
time improved in 21. Across the six affected lengths, geometric
mean gains in 8-bit, 16-bit, approximate 8-bit and approximate
16-bit were 0.88%, 0.75%, 0.91% and 0.84% for diffusion and 0.32%,
0.09%, 0.22% and 0.08% overall. Use the independent seven-length
sweep for the commit subject.

## 10. Separate attention scheduling from K/V layout

WARP suggested packing four rows of K and V into each contiguous
32 KiB transfer. On the 114-SM H100 the largest apparent benefit
at 1400 tokens came from the order of the work. The previous kernel
visited row groups within a head above 1280 tokens. Finish the heads
of a four-row group together through 1400 tokens, keeping the query
group as the fastest varying index. This reuses the existing 16-bit
kernel, producer layout and softmax math. Set
`AF3_DISABLE_LONG_ROW_HEADS=1` to restore the previous order.

With approximate 16-bit math, the following median times in µs
compare the same interleaved buffer in both orders against planar
Q with packed K/V. The packed run used the new order and disabled
TMA L2 promotion. The last column changes only promotion from the
new interleaved configuration. The packed column excludes packing.

| Tokens | Original | Group heads by row | Packed | Group by row, no promotion |
|---:|---:|---:|---:|---:|
| 1305 | 4127.86 | 3790.43 | 3840.23 | 3804.04 |
| 1400 | 4948.83 | 4685.79 | 4636.86 | 4701.01 |

For 1400 tokens the kernel processes 1400 rows, four heads and
1408 padded queries and keys. QK has inner dimension 32. The
weighted sum includes an extra eight columns for the denominator.
At 743 TFLOP/s the tensor work alone takes 2152 µs. The measured
4686 µs is 2.18× this bound, which excludes softmax and memory
traffic. A separate packing pass took about 1942 µs per launch.

For a byte comparison enqueue the device reference copy on the
same stream as the next output fill. A default-stream D2D copy
raced that fill in the standalone probe at 1305 tokens. After
ordering the copy, all output bytes matched at 800, 1000, 1200,
1305 and 1400. Run `bash dev/probes/quad_balance.sh` to check
both index orders and both softmax modes for every length from
1281 to 1400. It extracts the production indexing lambda and
checks that each row group, head and query tile is visited once.

The full AF3 comparison alternated ordinary and grouped scheduling
in one candidate binary after warming each setting. All 19 outputs
matched at each point. Both pairs improved in each case.

| Tokens | Mode | Original ms | Grouped ms | Saved ms |
|---:|---|---:|---:|---:|
| 1305 | 16-bit | 17418.65 | 17138.45 | 280.20 |
| 1305 | 16-bit approx | 16130.90 | 15620.95 | 509.95 |
| 1400 | 16-bit | 19913.60 | 19596.45 | 317.15 |
| 1400 | 16-bit approx | 18137.50 | 17742.15 | 395.35 |

At 1345–1400 the approximate kernel in this experiment sliced the row
dimension into groups of at most 360. The standalone comparison
above uses the entire row dimension. On a traced 1400-token fold
both production orders launched 4736 attention kernels. Grouping
heads cut their aggregate duration from 5907 to 5631 ms with 256 B
promotion unchanged. The CPU test also checks each slice.

## 11. Write transposed E4M3 values from the row projection

This path runs with 8-bit `--approx` on 114-SM Hopper when the full
row projection already emits scaled V for the four-row attention
kernel (577–1400 tokens). Set `AF3_DISABLE_PV8T=1` to restore the
FP16 value and probability path. The default math modes and 16-bit
`--approx` keep their original arithmetic.

WARP's e1c41ad3 uses a transposed value tile for the probability
product. The E4M3 WGMMA consumes 32 keys per instruction, twice
the FP16 width. Each warpgroup stages 32 channels of V and eight
constant channels for the denominator. The projection and the
constant columns both use a scale of 1/16. The 64-key tile uses
2,560 bytes per row including constants. Only 2,048 bytes per row
move through TMA. The constants stay in shared memory across stages
of the pipeline. The three-stage kernel needs 188,480 bytes per
CTA with the current query slot and barrier layout.

A separate transpose reads and writes the entire V array. On a
synthetic 1,000-token input with zero Q/K, random bias and signed
unit values, the consumer saved 184 µs while the pack took 210 µs.
At 1,400 it saved 259 µs while the pack took 405 µs. Full folds
have different score distributions and cache behavior. Time both
the producer and the consumer before deciding which layout to use.

### Direct store from the accumulator

In `toutGin90K`, a lane has two channels each for keys g and g+8
within a 16-key group. Exchanging one word with lane XOR 4 pairs
keys g and g+1 for even g. Two byte permutations selected by the
parity of g give each lane one channel and four adjacent bytes
in the order 0, 1, 8, 9. The next pair gives 2, 3, 10, 11.
This is the order of the packed probability fragment.

Write each word through the 64-byte shared memory swizzle and
issue one TMA store per tile. The producer skips the FP16 store.
Use a full tile even for short tails so each warp covers 16 keys
of a single row. The consumer masks out-of-range keys. The scratch
array uses 8,192 × L × ceil(L / 64) bytes, about 241 MiB at 1,400.
The projection passes its pointer through the current grid request.
Only the corresponding full-grid consumer reads it.

Run `bash dev/probes/quad_balance.sh` to test the store expression
against the inverse permutation for all 8,192 bytes. To check the
GPU path we also kept an experimental separate conversion of the
FP16 tile. With the column computation fixed, replacing the row
conversion with the direct store reproduced all 76 files at 600,
1,000, 1,305 and 1,400 tokens. That comparison tests layout and
rounding. Changing the probability and value precision itself
changes model outputs.

In a warm BAAB comparison with the same experimental executable,
changing row attention alone saved 48, 182 and 461 ms per fold at
600, 1,000 and 1,400 tokens. Each call retained ten recycles, all
200 diffusion steps and five samples.

The production row path was also checked at seeds 0–3 with five
samples each. For each sample take the mean of the chain pLDDTs,
then give each sample and seed equal weight. The changes from the
old 8-bit `--approx` path at 600, 800, 1,000, 1,200 and 1,400 tokens
were −0.05, +0.28, +0.57, +0.45 and −0.09 points. Across individual
seeds they ranged from −0.61 to +1.72. These are confidence changes
on the local panel. They do not measure structural accuracy.

## 12. Reuse the row value buffer for column attention

The fused row output and column input kernel already computes the
new pair, Q, K, V and bias. The usual warpgroup holds one a and
64 consecutive b positions in the pair array. That gives it only
one key for each column. Following WARP's transposed tile approach,
load **64 positions along a at fixed b** instead. This changes
which positions a warpgroup owns without changing the order of
the channels in the normalization or the matrix products.

The pair and gathered input maps take boxes of 64 channels by
one b by 64 a. Write Q and K into the existing column buffer with
a contiguous group of 64 keys. Both projections call the same
`gin90::packTransposedV` helper. Keep the original bias coordinates
by reversing the swap flag when the two tile axes exchange roles.

Column projection follows row attention on the same stream. Pass
the consumed row V pointer directly to the new producer. This
avoids a second allocation and limits the new kernel to full grids
that already used the transposed 8-bit `--approx` row path.
Set `AF3_DISABLE_COL_PV8T=1` for row only or `AF3_DISABLE_PV8T=1`
for the original FP16 probability and value products on both axes.

The last column tile still writes a full 64 keys. In particular,
a 1–16 position tail cannot leave part of the final 32-key MMA
reading stale bytes. The consumer masks padded scores. Run
`bash dev/probes/quad_balance.sh` for the CPU coverage check over
577–1400 tokens. The direct column prototype matched 133 files
against a separate GPU conversion across the five affected sweep
sizes, 783 and 1305. The latter two have 15 and 25 live keys in
the last tile.

### Where the time went

At 1400 tokens the production CUPTI trace recorded 592 launches
of the fused projection. Their total **increased** from 1025 to
1050 ms. Combined row and column attention fell from 4238 to
3793 ms over 1184 launches. A projection-only benchmark would
have rejected the change. These traced totals include run-to-run
variation. Use untraced whole folds for the headline.

For the projection, five 128×128 products plus the eight-channel
bias over 1400×1408 positions give a 440 µs tensor floor at
743 TFLOP/s. Reading the pair and gathered inputs takes 512 bytes
per position. Writing the pair, Q, K and bias takes 520 bytes per
position, plus 128 bytes per padded position for V. If these
arrays stream through HBM, the local read and write rates give
1155 µs. The median 1778 µs is 1.54× that bandwidth estimate.
For attention, four heads, 1400 rows, 1408 padded queries and
keys, and widths 32 and 40 at 1407 TFLOP/s give a 1136 µs tensor
floor. The measured median of 3211 µs is 2.83× this floor, which
excludes softmax, synchronization and memory traffic.

Changing the tile that varies fastest shifted trunk time by
less than 4 ms per fold at 600, 1000 and 1400. Keep consecutive
b positions on successive warpgroups. Prefetching the gathered
input saved 3.25, 14.55 and 2.25 ms of trunk time at those lengths
in one paired trial. Both variants used 254 registers and zero
stack bytes. The prefetch effect was small relative to the change
in the attention product.

Across the seven-size production sweep, the 8-bit `--approx`
geomean moved from 2.12758× to 2.16163× versus main. The five
affected sizes saved 30, 91, 160, 298 and 434 ms per fold. Over
seeds 0–3 the direct path reproduced all 380 output files from
the separate conversion. Against the previous row-only arithmetic,
mean chain pLDDT changed by −0.23, +0.27, −0.30, −0.14 and −0.24
points respectively. These are local confidence measurements.
The 601-token ATP control stays outside the protein-only path and
matched all 123 files over eight seeds.

### Pair two queries in template attention

The template stack uses four heads of width 16. Adapt the four-row,
two-query schedule from NEON `31088e8d` and OPUS `ca76ec26` /
`30143ced`. A single 4D TMA fetch loads both K and V for four
rows. Each consumer warpgroup keeps the query and gate for two
64-position tiles in registers. While one tile accumulates values,
the other forms scores. A 24-column FP32 product accumulates the
16 value columns and the softmax denominator using a strip of ones.
The kernel uses hardware half exponentials in both modes.

The 640-thread block uses 198,752 bytes of shared memory. Four
32 KiB stages hold bias and K/V, two 32 KiB slots hold queries
and gates, and 2,144 bytes hold ones and barriers. For an odd
query count the final pair loads the first tile twice. The second
result has no live output rows. This preserves the barrier schedule
at the cost of one redundant tile.

Use this on 114-SM H100 for protein-only AF3 at 577–1,400 tokens.
`AF3_DISABLE_TEMPLATE_PAIR=1` restores the single-query schedule.
The 400-token exploratory run saved 3.7 ms in one paired comparison.
Keep the original short path pending more evidence.

| Tokens | Mode | Calls | Original kernel total ms | Paired kernel total ms | Tensor floor ms |
|---:|:---|---:|---:|---:|---:|
| 600 | 8-bit | 44 | 34.60 | 24.55 | 4.42 |
| 1000 | 16-bit | 88 | 139.58 | 101.74 | 19.56 |
| 1400 | 16-bit approximate | 176 | 354.52 | 270.93 | 52.60 |

These are single-fold CUPTI measurements of the development build.
For 44 full row sweeps, the tensor floor uses four heads, N rows,
queries rounded to 128, keys rounded to 16, and 2 × (16 + 24)
operations per score at 743 TFLOP/s. It ignores row padding, the
softmax, gates, memory traffic and barriers. The measured totals
are 5.55×, 5.20× and 5.15× that floor. Alternating warmed end-to-end
runs at 600 and 1000 saved 7.35 and 28.40 ms respectively.

The production sweep matched all 532 output files from `a9ac6abe`.
At 783 and 1,305 tokens, both default 8-bit and approximate 16-bit
matched the previous build across 76 additional files. Disabling
the new schedule matched all 380 files at the five affected sweep
lengths. The eight-seed ATP control used the fallback path.

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 19 outputs matched a9ac6abe in all 28 cases.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 569.90 | 652.60 | 556.20 | 651.00 |
| 400 | 2683.30 | 1455.20 | 1688.10 | 1405.50 | 1679.80 |
| 600 | 5493.60 | 2913.85 | 3368.30 | 2548.25 | 3190.65 |
| 800 | 9790.20 | 5052.70 | 5906.30 | 4319.05 | 5563.15 |
| 1000 | 15623.00 | 7924.30 | 9187.75 | 6575.40 | 8474.75 |
| 1200 | 23465.00 | 11867.75 | 13796.95 | 9770.25 | 12608.75 |
| 1400 | 33648.50 | 16701.95 | 19485.70 | 13397.80 | 17769.50 |
| Geomean | 1.0000× | 1.8943× | 1.6333× | 2.1701× | 1.7255× |
| Change vs a9ac6abe | | +0.52% | +0.41% | +0.39% | +0.34% |

### Share short diffusion attention across both axes

For five samples, 16 heads and 193–208 tokens on the 114-SM H100,
the resident-bias path launches seven blocks per head. This updates
the earlier 80-block schedule. Use `AF3_DISABLE_TOK112=1` to restore
the four-query blocks. Other sample counts, widths, lengths and
on-demand bias paths retain their existing dispatch.

WARP proposed six L-shaped triples and one pair per head. Each
triple computes three corners of a two-sample, two-query rectangle.
The first two warpgroups share bias. The first and third share K/V.
The last block handles sample 4 and query tiles 1 and 2, so only
two groups participate and only one sample's K/V bytes count toward
the transfer barrier. All seven blocks for a head are consecutive.
Each sample receives all four queries exactly once.

| Block | Sample and query tile per warpgroup |
|---:|:---|
| 0 | (0,0) (1,0) (0,1) |
| 1 | (0,2) (1,2) (0,3) |
| 2 | (2,1) (1,1) (2,0) |
| 3 | (2,3) (1,3) (2,2) |
| 4 | (3,0) (4,0) (3,1) |
| 5 | (3,3) (4,3) (3,2) |
| 6 | (4,1) (4,2) |

Packing the query anchors in one immediate removes the 32-byte
stack frame nvcc 12.8 allocated for an indexed local array.
Run `bash dev/probes/tok112.sh` to compare every output byte at all
16 lengths in both precisions and both math modes. Each path starts
with a different output fill and the same nonzero query bias.

At 200 tokens, 80 sample-head pairs, 256 padded queries, 208 keys
and two width-48 products require 818 million tensor operations.
At 743 TFLOP/s that gives a 1.10 µs tensor floor. The busiest block
loads 3 × 40,960 + 10,240 + 36,864 = 169,984 bytes, or 2.30 µs at
74 GB/s per SM from L2. Each block reserves 170,048 bytes including
barriers. Neither floor includes softmax, gates or output stores.

The warm development trace saw 22.02 µs for default 16-bit, including
12.55 µs overlapping the preceding projection. This is 9.6× the L2
floor including overlap. The interval from projection start through
output projection completion fell from 31.17 to 30.08 µs. A schedule
with five three-query blocks per head instead measured 30.91 µs and
gave no repeatable full-fold gain. Rotating 24 buffers made both
schedules look promising in isolation. Keep measuring the whole
projection chain and alternating full folds.

Alternating production binaries at 200 tokens gave these full-fold
medians over 16 timed requests per binary. Each block used ABBA or
BAAB order. The repeat reversed the order and doubled the sample size.

| Mode | 87448314 ms | 112 blocks ms | Blocks faster |
|---|---:|---:|---:|
| 8-bit | 560.75 | 559.75 | 6/8 |
| 16-bit | 648.20 | 644.65 | 8/8 |
| Approx 8-bit | 557.65 | 558.40 | 4/8 |
| Approx 16-bit | 649.30 | 646.75 | 7/8 |
| 8-bit repeat | 571.25 | 569.60 | 13/16 |
| Approx 8-bit repeat | 562.50 | 562.05 | 9/16 |

Approximate 8-bit showed no consistent gain. Only the 200-token
row of the independent sweep below runs the new schedule.

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 19 outputs matched 87448314 in all 28 cases.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 571.50 | 650.60 | 542.70 | 646.80 |
| 400 | 2683.30 | 1455.50 | 1686.10 | 1409.60 | 1678.90 |
| 600 | 5493.60 | 2904.60 | 3363.65 | 2538.00 | 3186.55 |
| 800 | 9790.20 | 5053.70 | 5904.70 | 4316.65 | 5550.90 |
| 1000 | 15623.00 | 7930.30 | 9184.05 | 6575.75 | 8470.45 |
| 1200 | 23465.00 | 11874.85 | 13787.55 | 9763.65 | 12595.25 |
| 1400 | 33648.50 | 16695.05 | 19454.75 | 13378.80 | 17754.90 |
| Geomean | 1.0000× | 1.8940× | 1.6353× | 2.1789× | 1.7287× |
| Change vs 87448314 | | -0.01% | +0.12% | +0.40% | +0.18% |

### Relink individual attention kernels

Use a dedicated cache primed by `dev/astra/split_build.py` on x86-64.
Choose a specialization from a GPU trace and copy its generated shard
to a scratch directory. Keep the basename and edit only its kernel body.

```bash
trial=$(mktemp -d)
symbol=$(nm -u "$cache/attention.o" | awk '/streamRows16_D16_4x2KILi32EE/ {print $NF}')
shard=$(grep -l '^template __global__ void fl90::streamRows16_D16_4x2K<32>' "$cache"/flash90-*.cu)
cp "$shard" "$trial/"
"$EDITOR" "$trial/${shard##*/}"
python3 -m dev.astra.relink --cache "$cache" --dest "$trial/linked" \
    --edit "$symbol" "$trial/${shard##*/}"
```

Repeat `--edit` for concurrent builds. Use a fresh destination every
time. The tool gives each replacement a unique name and redirects only
the selected references in a copy of `attention.o`. It checks host launch
relocations and leaves the original objects intact. Check a trace of
`linked/cf-af3` against `linked/names.txt` to confirm actual dispatch.
Use the normal production build for final measurements.

On CUDA 12.8 two simultaneous body edits took 3.4–3.6 seconds to build
and link. At 600 tokens two folds launched the replacements 2,368 and
88 times with zero calls to the original names. All 19 outputs matched.
Restoring both bodies reproduced the original kernel machine code.

### Match both short feed-forward grids to 114 SMs

For the AF3 five-sample, 16-bit path with 1,008 padded rows,
use the 144-row up projection suggested by NEON. Seven row tiles
and 16 channel tiles make 112 blocks. The down projection takes
nine 112-row tiles and twelve 64-channel tiles, or 108 blocks.
Both issue one weight tile before waiting for the previous grid.
The down projection uses the same FP32 accumulation order as the
existing short output projection, with 1,536 input channels.

A synthetic graph rotated 24 weight sets through each pair of
projections. Each of 16 blocks timed the four choices in forward
and reverse order with a rotating starting point. Each timing
covered 40 graph launches. All 24 output matrices matched cuBLAS
byte for byte with the original up projection as reference.

| Up | Down | Median µs per pair |
|---|---|---:|
| Streaming | cuBLAS NN | 27.48 |
| Streaming | 112 rows | 24.72 |
| 144 rows | cuBLAS NN | 23.69 |
| 144 rows | 112 rows | 21.90 |

At 743 TFLOP/s the tensor floors are 6.40 µs for the up projection
and 3.20 µs for the down projection. The combined time is 2.28×
the tensor floor including the gate, stores and launch costs.
In a separate overlap control, enabling programmatic dependent
launch on the same down kernel saved a median 2.02 µs per pair.
With the 192-row streaming up projection, the down kernel lost
to cuBLAS at 2,000 and 6,000 rows in all 16
blocks. The production selection stays at 1,008 rows.

Set `AF3_DISABLE_SHORT_UP=1` or `AF3_DISABLE_SHORT_DOWN=1`
before startup to restore each original projection independently.

Run the four-way comparison on an idle 114-SM H100 with
`CHAIN_LOCK=/tmp/cf-lock bash dev/probes/diff_chain.sh short-ffn`.
The output gives one row of microseconds per block. The combined
schedule won all 16 blocks against each of the other three choices.

At 400 tokens the active baseline actually streams 128 rows
per block. Replacing that projection alone with the 144-row
kernel saved 0.95 ms in default and 0.30 ms in approximate
16-bit development folds. The latter won only four of eight
blocks. The production version keeps the 128-row kernel here.

At 200 tokens the production comparison used 16 timed calls per
binary after warmup. Each pair of ABBA and BAAB blocks balanced
the order. Each mode matched all 19 files from a7eaf4ee.

| 16-bit mode | a7eaf4ee ms | Both projections ms | Faster blocks |
|---|---:|---:|---:|
| Default | 650.30 | 636.50 | 7/8 |
| Approximate | 646.95 | 634.00 | 7/8 |

Only the 200-token 16-bit cases use the new schedule in this sweep.

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 19 outputs matched a7eaf4ee in all 28 cases.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 570.30 | 635.10 | 549.20 | 633.40 |
| 400 | 2683.30 | 1457.20 | 1685.30 | 1408.30 | 1678.80 |
| 600 | 5493.60 | 2913.40 | 3363.50 | 2531.60 | 3191.90 |
| 800 | 9790.20 | 5054.50 | 5908.75 | 4307.25 | 5557.05 |
| 1000 | 15623.00 | 7931.30 | 9201.40 | 6574.45 | 8502.65 |
| 1200 | 23465.00 | 11871.55 | 13800.25 | 9769.55 | 12617.50 |
| 1400 | 33648.50 | 16715.20 | 19485.20 | 13389.55 | 17759.10 |
| Geomean | 1.0000× | 1.8931× | 1.6399× | 2.1765× | 1.7317× |
| Change vs a7eaf4ee | | -0.05% | +0.28% | -0.11% | +0.18% |

The sweep used cpp 4a5c34e. The release updates cpp to b057e73
for the weight download cleanup fix. After rebuilding, all 1,575
GPU text sections were byte-identical. The AF3 gate passed again
and 152 files matched across all modes at 200 and 400 tokens.

### Pack keys and values in the projections

WARP's layout puts four 2 KiB key tiles in the first half of a
16 KiB transfer. The second half holds four groups of eight
value channels. Each group interleaves four rows in 512-byte
pieces. The value descriptor steps 2048 bytes between groups.
Its fifth group lands on the fixed denominator tile in shared
memory. The row and column projections write the layout directly.

The 114-SM path uses this layout with transposed V in 8-bit
`--approx` at 577–1400 tokens divisible by four. Both directions reuse the same
full-grid allocation of 1024 bytes per pair. Compact queries
use the first 128 × N² bytes. Packed K/V uses the next
16384 × N × ceil(N/64) bytes. At 1400 tokens this fits in
721 MiB and eliminates the old separate 240.625 MiB V allocation.
Set `AF3_DISABLE_PACKED_KV=1` before startup for the previous
layout.

A separate control used a four-dimensional TMA box for V alone.
At 1400 its isolated median fell from 3387 to 3296 µs. Inside
AF3 the attention median stayed at 3225 µs. Test the producers
and the consumer together before deciding which layout to keep.

Each column gives milliseconds saved per warm fold in a separate
paired comparison. The first three columns are development
controls. The final column compares the combined change directly
with 93381412, using two timed calls per binary in alternating
ABBA and BAAB blocks across sizes. All 19 files matched at every
size. The five paired ratios give a geometric mean of 1.00894×.

| Tokens | V alone | Packed ABBA | Packed BAAB | Packed with compact Q |
|---:|---:|---:|---:|---:|
| 600 | -0.70 | 13.05 | 13.40 | 22.25 |
| 800 | -3.50 | 21.65 | 16.55 | 33.65 |
| 1000 | 3.00 | 40.95 | 43.75 | 62.05 |
| 1200 | -0.70 | 71.60 | 69.20 | 100.95 |
| 1400 | 3.30 | 101.15 | 115.25 | 107.30 |

Against the separate packed buffer, compact Q saved another
9.45, 21.50 and 35.30 ms in direct comparisons at 600, 1000
and 1400. At 1400 the traced median against the original
layout fell from 3225 to 3192 µs for attention, from 1934 to
1889 µs for the row projection and from 1776 to 1750 µs for
the column projection. Attention ran at 2.81× the 1136 µs
E4M3 tensor floor above. Each projection issues five 128-wide
products and one eight-wide bias product over 1400 × 1408
positions. At 743 TFLOP/s the 440 µs FP16 tensor floor puts
the two projections at 4.29× and 3.98× respectively.

The 601-token ATP fixture exercises the fallback. A 692-token
fixture exercised the packed path using the 261-, 200- and
200-residue chains plus ATP. All 123 files matched 93381412
over eight seeds and five samples each. Mean ligand bond error
was 0.04960 Å in both runs.

The short grids keep the old layout but share projection code.
Paired tests against 93381412 in both orders averaged 1.15 ms
slower at 200 and 0.98 ms slower at 400. Including those two
sizes gives 1.00598× over the seven paired comparisons. The
table below uses independent sweeps for the release history.

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 19 outputs matched 93381412 in all 28 cases.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 573.70 | 638.00 | 560.60 | 631.80 |
| 400 | 2683.30 | 1458.80 | 1687.20 | 1417.10 | 1679.90 |
| 600 | 5493.60 | 2911.30 | 3367.10 | 2521.55 | 3216.60 |
| 800 | 9790.20 | 5044.55 | 5913.85 | 4280.70 | 5554.65 |
| 1000 | 15623.00 | 7928.35 | 9212.35 | 6529.35 | 8470.25 |
| 1200 | 23465.00 | 11888.85 | 13821.25 | 9684.45 | 12601.65 |
| 1400 | 33648.50 | 16727.65 | 19526.20 | 13265.00 | 17785.25 |
| Geomean | 1.0000× | 1.8914× | 1.6369× | 2.1791× | 1.7313× |
| Change vs 93381412 | | -0.09% | -0.18% | +0.12% | -0.03% |

### Remove unused edge handling from row projections

The incoming triangle update and row projection share a kernel.
A regular work item handles 64 positions of one row. A short tail
can instead use four 16-position segments from adjacent rows.
The host already knows when there are no such work items.
Use that information in both TMA input paths, the row and
column calculations and the prefetch into registers.

At 577–1400 tokens on 114 SMs with 8-bit queries and keys, select
the full-tile specialization when `useEdge` is false. The last
tile can have fewer than 64 live positions. TMA bounds still
apply. Both transposed V paths use this schedule even for a
one-position tail. Without transposed V, residues 1–16 modulo
64 keep the four-row edge path. The folded and unfolded forms
retain their original arithmetic. The packing decision is now
a template parameter, including for the short-grid fallback.

To compare the projection with d936db30 on an idle H100 PCIe,
run the following from the checkout.

```bash
TOUT_REF=d936db30 bash dev/probes/toutgin90.sh --row-default
TOUT_REF=d936db30 bash dev/probes/toutgin90.sh --row-layout
TOUT_REF=d936db30 bash dev/probes/toutgin90.sh --row-layout 577 580 601 641 801 1305
```

The two arms first use independent output buffers, then share
addresses for timing. The probe checks every byte of the pair,
bias, QKVG and any separate V buffer. In a 1400-token production
trace the median over 1184 launches fell from 1832 to 1737 µs
in default 8-bit and from 1881 to 1740 µs in approximate 8-bit.
Five 128-wide projections plus the eight-wide bias over
1400 × 1408 positions give a 440 µs tensor floor at 743 TFLOP/s.
The two medians are 3.95× that floor, which excludes normalization,
activation, synchronization and memory traffic.

Moving only the packing decision out of the kernel saved 1.18
and 1.48 ms per approximate fold at 200 and 400 tokens. At 1400
it saved 9.25 ms. Removing the four unused edge tests as well
raised the saving at 1400 to 50.20 ms in a separate comparison.
Direct two-byte global query stores cost about 15% in the
isolated projection, so queries still use TMA.

In a separate packed attention experiment, splitting the TMA
commands among two or four issuing warps gave no improvement
at any of the five lengths. At 1400 the medians for one, two
and four warps were 3151, 3205 and 3206 µs. All output bytes
matched. Keep a single warp issuing those transfers.

Each timing block used two warm calls per binary in ABBA or
BAAB order. The table gives mean milliseconds saved per fold
against d936db30. Both 200 and 400 use six blocks per mode.
The remaining lengths use one each, plus six reverse blocks
at 600 and 800 in approximate mode. All measurements count,
including the first 800-token block that lost 20.00 ms when
diffusion slowed by 30.80 ms. The follow-up averaged 8.48 ms
faster. At 200 in default mode the trunk accounted for 1.02 ms
of the 5.03 ms saving, so the projection alone cannot explain
that full difference.

| Tokens | Default 8-bit saved ms | Approximate 8-bit saved ms |
|---:|---:|---:|
| 200 | 5.03 | 0.67 |
| 400 | 1.31 | 1.68 |
| 600 | 4.80 | 2.34 |
| 800 | 1.75 | 4.41 |
| 1000 | 29.75 | 30.40 |
| 1200 | 24.80 | 32.00 |
| 1400 | 19.75 | 50.20 |

The geometric mean of the seven paired speed ratios was
1.00267× in default 8-bit and 1.00230× in approximate 8-bit.
The release table below compares separate sweeps.

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 19 outputs matched d936db30 in all 28 cases.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 569.60 | 636.50 | 563.20 | 632.80 |
| 400 | 2683.30 | 1456.80 | 1687.40 | 1419.60 | 1686.30 |
| 600 | 5493.60 | 2913.30 | 3367.25 | 2544.60 | 3194.10 |
| 800 | 9790.20 | 5059.05 | 5917.45 | 4279.10 | 5561.75 |
| 1000 | 15623.00 | 7920.35 | 9204.90 | 6501.65 | 8503.60 |
| 1200 | 23465.00 | 11858.90 | 13798.30 | 9642.15 | 12607.75 |
| 1400 | 33648.50 | 16677.90 | 19501.65 | 13228.55 | 17757.95 |
| Geomean | 1.0000× | 1.8945× | 1.6382× | 2.1780× | 1.7307× |
| Change vs d936db30 | | +0.16% | +0.08% | -0.05% | -0.04% |

### Pack 16-bit keys and values in the row projection

On a 114-SM H100 the four-row AF3 path can place Q at the start
of the projection buffer and K/V directly in the order the attention
kernel reads. This uses NEON X114's SW64 operand layout. A single
128 × 32 × 4 byte TMA store distributes each K or V tile over four
heads. The consumer loads a 32 KiB box per head with one 3D copy.
The query prefix and padded suffix fit in the original allocation.
The path requires 577–1400 tokens in groups of four. Set
`AF3_DISABLE_KV16=1` to use the previous layout.

`bash dev/probes/toutgin90.sh --row-half 580 600 644 800 1000 1200 1348 1400`
unpacks live Q/K/V elements and compares them, the pair update and
the bias exactly in both 16-bit modes. All 16 comparisons passed.
In a separate experiment the column projection needed a different
traversal to own full key tiles. At 1,000 tokens in default 16-bit
the combined path cost 15.4 ms while the row change alone saved
17.5 ms. The column layout stays unchanged.

In a warm 1,400-token approximate run the median row projection
fell from 2,125 to 2,088 µs over 592 blocks. The four attention
slices together fell from 4,810 to 4,796 µs per block. At 743
TFLOP/s these are 4.75× the 440 µs projection tensor floor and
2.23× the 2,152 µs attention floor for four heads, 1,400 rows,
1,408 padded queries and keys, and widths 32 and 40. The trace
saved 18.48 ms in the producer and 1.01 ms in row attention.
The independent uninstrumented comparison saved 64.75 ms overall.

In alternating ABBA or BAAB runs after one warm-up per worker,
nine of ten paired means improved. The geometric mean change
over 600–1,400 tokens was +0.11% in 16-bit and +0.28% with
`--approx`. Default 800 cost 4.55 ms. All 19 files matched at
each length in both modes. The separate release sweep follows.

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 19 outputs matched 7cf0193c in all 28 cases.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 571.60 | 634.60 | 561.10 | 633.10 |
| 400 | 2683.30 | 1457.20 | 1688.40 | 1429.50 | 1682.00 |
| 600 | 5493.60 | 2913.85 | 3359.15 | 2536.10 | 3183.80 |
| 800 | 9790.20 | 5056.40 | 5890.80 | 4273.65 | 5528.80 |
| 1000 | 15623.00 | 7915.50 | 9171.95 | 6495.85 | 8447.40 |
| 1200 | 23465.00 | 11855.10 | 13774.50 | 9620.60 | 12586.10 |
| 1400 | 33648.50 | 16683.30 | 19424.25 | 13211.40 | 17711.90 |
| Geomean | 1.0000× | 1.8938× | 1.6425× | 2.1798× | 1.7362× |
| Change vs 7cf0193c | | -0.04% | +0.27% | +0.08% | +0.32% |

## OpenBind-0 on the 114-SM H100

The Hopper protein dispatch now includes OpenBind-0. The runtime
checks the four non-protein and modification flags on every job.
Mixed complexes and exact inference retain the original dispatch.
Set `OB0_DISABLE_SHARED=1` before starting the process to compare
with that path. The default keeps the original number of recycles,
diffusion steps and samples. The approximate paths require `--approx`.

At 1,400 tokens, both approximate modes tripped the nonfinite pair
attention guard with V/16. Disabling the transposed value layout alone
also failed in 8-bit. NEON X115 suggested V/32 for 16-bit. Applying
the same factor to V and to the constant denominator columns in
both modes doubles the accumulator headroom. The quotient is unchanged
in real arithmetic. Rounding can change, particularly for small E4M3
values. The guard remains enabled. All seven lengths passed.

To reproduce the wall-time sweep using an existing checkout of
28175e1d and a fresh results directory, run the following.

```bash
python3 dev/astra/prepare_sweep.py --family openbind0 "$inputs"
python3 dev/astra/sweep.py --family openbind0 --ref "$main/cf-af3" --new ./cf-af3 \
  --bundle "$HOME/.cache/localfold/af3am-openbind0" --inputs "$inputs" \
  --results "$results" --lock /tmp/cf-lock --title "share Hopper protein kernels"
```

H100 PCIe 350 W, CUDA 12.8. Each job uses seed 1, three recycles,
1,024 MSA rows, 200 steps and five samples. Times below are the
mean wall milliseconds of calls two and three on a resident worker,
including output writing. Main uses 28175e1d in its default mode.
The old branch at 9088b383 measured 1.6747× and 1.4341× in default
8-bit and 16-bit on this protocol.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 439.49 | 486.09 | 428.72 | 487.82 |
| 400 | 1643.77 | 957.14 | 1098.79 | 937.51 | 1099.78 |
| 600 | 3106.51 | 1749.69 | 1967.34 | 1573.34 | 1882.96 |
| 800 | 5164.52 | 2795.17 | 3207.95 | 2463.80 | 3027.86 |
| 1000 | 7938.60 | 4146.13 | 4707.25 | 3524.72 | 4413.87 |
| 1200 | 11492.65 | 5930.22 | 6799.21 | 4961.67 | 6295.26 |
| 1400 | 16152.59 | 8089.82 | 9438.94 | 6591.84 | 8664.84 |
| Geomean | 1.0000× | 1.8147× | 1.5931× | 2.0412× | 1.6686× |

Each of the 28 cases reproduced its own 19 files across all
three calls. Five-sample mean chain pLDDT moved by −0.13 to
+0.91 points versus main. This checks confidence on one family
of inputs. It does not establish accuracy on unrelated targets.
The 692-token ATP test matched all 123 files across eight seeds
against 9088b383. AF3 matched all 152 files across both modes
and precisions at 600 and 1,400 tokens.

A separate 16-bit approximate trace on the development build
showed overlap between the SwiGLU down projection and normalization.
At 600 tokens their median durations were 36.42 and 24.86 µs.
The median interval from projection start through normalization
end was 42.88 µs. At 1,000 the corresponding numbers were 31.62,
15.58 and 46.50 µs. At 743 TFLOP/s the 1,536 × 768 projection
with five samples has useful tensor floors of 9.53 and 15.88 µs.
The measured projections took 3.82× and 1.99× those floors.

### Short token attention at 200 and 400

With five samples, 16 heads and resident bias at 193–208 tokens,
each key and value tile now arrives in a single 48-channel transfer.
Adapted from NEON X115, the layout uses the 128-byte TMA swizzle
and leaves 16 channels of padding in shared memory. The attention
product uses one 48-column WGMMA per 16 keys and retains FP32
accumulation. The 112-block schedule uses 196,672 shared bytes per
block. The earlier 80-block schedule uses 208,960.

At 385–448 tokens, approximate mode now shares the six-warpgroup
schedule with default mode. It keeps its existing packed exponential
and the threshold of eight for updating the running maximum.
The seven query tiles and five samples still use six blocks per head.
Set `AF3_DISABLE_TOK6=1` for the two-query comparison.

Run `bash dev/probes/tok112.sh` and `bash dev/probes/tok112.sh --six`
for schedule comparisons across all 80 lengths in both precisions
with and without approximations. All 320 output comparisons passed.
The 112-block kernel also matched the original transfer layout
byte for byte at each of its 16 lengths.

Median isolated 8-bit approximate times fell from 9.74 to 9.23 µs
at 200 and from 18.85 to 15.11 µs at 400. Each median covers five
timed batches after a warm-up, 500 or 200 launches per batch
respectively. At 743 TFLOP/s, the two 48-channel matrix products
for 80 sample-head pairs give padded tensor floors of 1.10 µs
(256 × 208) and 3.70 µs (448 × 400). The new kernels took 8.39×
and 4.08× those floors, including softmax and gating.

Across eight warm measurements per arm in repeated ABBA/BAAB
order, 200-token OpenBind-0 wall time fell by 7.00 and 5.85 ms
in default 8-bit and 16-bit, and 1.29 and 3.26 ms with --approx.
At 400, approximate 8-bit and 16-bit saved 18.79 and 15.46 ms.
The 200-token default 16-bit diffusion stage saved 1.90 ms.
Most of its total gain was in the unchanged trunk.

In the separate seven-length sweep default 16-bit fell from
1.5931× to 1.5851×. The other three geometric means improved.
All 532 OpenBind-0 outputs matched 1e2c84db. The AF3 recheck
at 200 and 400 matched all 152 files. The 692-token ATP audit
matched 123 files across eight seeds. AF3, AF2 and EF2 gates passed.

OpenBind-0 wall milliseconds vs 28175e1d on the 350 W H100 PCIe,
seed 1, three recycles, 200 steps, five samples, 1,024 MSA rows.
Each value averages resident requests two and three.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 437.68 | 486.43 | 424.23 | 484.64 |
| 400 | 1643.77 | 957.62 | 1106.06 | 912.81 | 1081.96 |
| 600 | 3106.51 | 1734.38 | 1977.26 | 1562.50 | 1877.49 |
| 800 | 5164.52 | 2792.60 | 3218.25 | 2456.33 | 3032.54 |
| 1000 | 7938.60 | 4140.31 | 4761.75 | 3534.79 | 4415.96 |
| 1200 | 11492.65 | 5935.51 | 6847.33 | 4988.15 | 6309.34 |
| 1400 | 16152.59 | 8112.63 | 9449.18 | 6640.17 | 8682.48 |
| Geomean | 1.0000× | 1.8176× | 1.5851× | 2.0505× | 1.6732× |

### Fetch K and V together for two query tiles

In the two-query, three-stage schedule the key and value blocks
occupy adjacent 8 KiB slots. A four-dimensional TMA box covers
48 channels, 64 keys, two projections and one sample. The projection
axis advances by one model width. The barrier still counts only
12 KiB of payload. The extra space holds the padding for the
128-byte swizzle. The 32 KiB stage includes two 8 KiB bias tiles.
Three stages plus 12 KiB reused for queries, gates and outputs
fit two blocks per SM, including the barriers.

The last QK instruction starts at channel 32 in the same swizzled
tile. A single 48-column WGMMA replaces the two PV instructions
per 16 keys and retains FP32 accumulation. The kernel waits for
the same full stage before QK. The 3-projection input layout and
the persistent grid keep their previous transfers.

Run `bash dev/probes/tok112.sh --paired` to compare against split
32+16 transfers. All four modes matched at 261 tokens, eight
lengths covering the four final tile widths between 449 and 512,
and all five standard lengths from 600 through 1,400 tokens.
A separate version with two 3D transfers also matched. In a
reverse-order repeat the single 4D box and two 3D boxes were
close. The 4D box improved isolated kernel throughput over the
previous layout by 8.7% in 8-bit and 5.6% in 16-bit. Approximate
mode improved by 5.1% and 6.4%, respectively.

At 600 tokens the isolated default 8-bit median fell from 35.20
to 30.80 µs. At 1,400 it fell from 169.03 to 159.01 µs.
At 743 TFLOP/s the tensor floors for QK and PV are 8.04 and
40.98 µs respectively. These count 80 sample-head pairs, 48
channels, queries rounded up to 64 and keys rounded up to 16.
The new times were 3.83× and 3.88× those floors.

Eight paired full-fold comparisons against 471b023d used one
warm-up per worker followed by ABBA or BAAB. Diffusion improved
in all eight. Wall time improved in seven. At 1,200 tokens in
approximate 16-bit, diffusion saved 30.30 ms and wall time rose
by 1.36 ms. At 1,400 tokens, approximate 8-bit and default 16-bit
saved 58.59 and 31.53 ms of wall time respectively.

OpenBind-0 wall milliseconds vs 28175e1d on the 350 W H100 PCIe,
seed 1, three recycles, 200 steps, five samples, 1,024 MSA rows.
Each value averages resident requests two and three.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 439.82 | 486.39 | 428.34 | 483.28 |
| 400 | 1643.77 | 957.91 | 1102.92 | 910.56 | 1082.49 |
| 600 | 3106.51 | 1729.10 | 1969.28 | 1557.93 | 1872.74 |
| 800 | 5164.52 | 2783.87 | 3200.35 | 2448.29 | 3021.01 |
| 1000 | 7938.60 | 4132.85 | 4735.30 | 3525.88 | 4392.77 |
| 1200 | 11492.65 | 5911.92 | 6798.95 | 5004.01 | 6274.90 |
| 1400 | 16152.59 | 8071.12 | 9392.56 | 6613.23 | 8630.13 |
| Geomean | 1.0000× | 1.8207× | 1.5922× | 2.0512× | 1.6793× |

All 532 OpenBind-0 outputs matched 471b023d. The AF3 recheck
at 600 and 1,400 matched all 152 files. The 692-token ATP audit
matched 123 files across eight seeds. AF3, AF2 and EF2 gates passed.

### Double buffer queries in approximate 8-bit pair attention

WARP suggested using spare shared memory for a second query slot.
The three-stage transposed-value path now uses 221,264 bytes per
block. Three 51,200-byte stages, a 2,048-byte constant region,
two 32,768-byte query slots and ten eight-byte barriers fit on
one SM. The producer starts the next query before stage zero.
It can do so while the preceding item is still using its query.
Each slot has its own full and empty barriers. The phase changes
only when that slot is reused. Other paths retain one slot.

In OpenBind-0, each warm fold issued 456 calls of this kernel.
At 1,000 tokens the median fell from 1,230.1 to 1,206.8 µs and
the sum per fold from 565.1 to 555.7 ms. At 1,400 the median
fell from 3,184.7 to 3,153.4 µs and the sum from 1,464.8 to
1,451.3 ms. At 1,407 TFLOP/s for E4M3, four heads, N rows,
64-padded query and key counts and 2 × (32 + 40) operations
per score give floors of 429.3 and 1,136.2 µs. The new medians
were 2.81× and 2.78× the floors.

An initial paired trial lost 7.44 ms of wall time at 1,400.
A longer repeat used one warm-up per worker and four timed calls
each in balanced order. At 600 and 800 tokens it cost 0.79 and
0.98 ms. At 1,000, 1,200 and 1,400 it saved 7.74, 8.34 and
12.70 ms. All output hashes matched 949f79b4 in both trials.

OpenBind-0 wall milliseconds vs 28175e1d on the 350 W H100 PCIe,
seed 1, three recycles, 200 steps, five samples, 1,024 MSA rows.
Each value averages resident requests two and three.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 436.94 | 485.60 | 424.38 | 485.16 |
| 400 | 1643.77 | 985.17 | 1104.34 | 946.92 | 1108.54 |
| 600 | 3106.51 | 1729.39 | 1969.18 | 1548.69 | 1873.58 |
| 800 | 5164.52 | 2780.91 | 3198.14 | 2429.37 | 3021.50 |
| 1000 | 7938.60 | 4126.42 | 4737.08 | 3513.48 | 4400.91 |
| 1200 | 11492.65 | 5911.64 | 6802.66 | 4959.62 | 6280.38 |
| 1400 | 16152.59 | 8066.82 | 9403.49 | 6581.83 | 8629.24 |
| Geomean | 1.0000× | 1.8159× | 1.5920× | 2.0515× | 1.6719× |

All 532 OpenBind-0 outputs matched 949f79b4. The AF3 recheck
at 600 and 1,400 matched all 152 files. The 692-token ATP audit
matched 123 files across eight seeds. AF3, AF2 and EF2 gates passed.

The independent seven-length sweep includes slow calls at 400,
where this path is inactive. Rerunning both binaries at 400 gave
924.30 and 919.46 ms in approximate 8-bit, and 1,084.37 and
1,084.00 ms in approximate 16-bit. These additional measurements
are excluded from the table and title.

### Overlap atom residual loads and reuse the attention buffer

On the 80-row atom path, each warp handles two positions across
five samples. Each lane loads ten FP32 residual vectors alongside
the incoming attention values. The vectors remain in registers
through the output projection, normalization and feed-forward
network. There is no change to the reduction order or rounding.

The folded 256-channel network has four 64-channel chunks and a
three-slot weight ring. The attention projection starts in slot 0.
Chunks 0, 1, 2 and 3 then use slots 1, 2, 0 and 1. Previously,
chunk 3 waited until the down product for chunk 0 was complete.
Now the four warps release slot 1 after the **up** product for
chunk 0. Its down weights stay at the end of slot 1. The producer
writes only the new up weights there and puts the final 16 KiB
down tile into the retired 21,760-byte attention buffer. The proxy
fence and 256-thread barrier after normalization precede the
release, so every consumer has finished reading that buffer.
Staging all four up tiles separately cost register spills and was
slower in the isolated test.

At 114 SMs, use bundled tiles through seven waves when doing so
saves at least one wave over five separate 64-row grids. Keep the
existing sample-count, alignment and upper size checks. The
following tests compare against the original 64-row path and
check the final encoder and decoder updates separately.

```bash
export ATOM_CHAIN=1 ATOM_ROTATE=1 ATOM_LOCK=/tmp/cf-lock
ATOM_CARRY80=1 bash dev/probes/atom_tiles.sh 21760 21920 24000 27360 27520 29120 29280 32000 36480 36640 40000 45600 45760 48000 54720 54880 56000 57600
ATOM_FINISH=1 bash dev/probes/atom_tiles.sh 8000 16000 24000 32000 40000 48000 56000
```

All 100 path comparisons were byte-exact. With six rotating
input sets at 40,000, 48,000 and 56,000 rows, the unmasked FFN
and following QKV projection took 149.0, 182.3 and 211.7 µs.
The 64-row control took 158.3, 191.1 and 218.6 µs.

CUPTI measured 1,200 folded FFN calls per approximate 8-bit
OpenBind-0 fold. At 800 tokens, median kernel time fell from
81.47 to 74.07 µs and the sum from 98.35 to 89.67 ms. At 1,400,
the median fell from 153.31 to 140.58 µs and the sum from
184.06 to 169.02 ms. Both production builds report 168 registers
and zero stack or local bytes for the transposed kernel.

At 32,000 and 56,000 atom rows, the attention output, two up
projections and down projection issue 2 × 128 × (128 + 3 × 256)
FLOPs per row. The 743 TFLOP/s floor is 9.88 and 17.29 µs.
Each block loads 224 KiB of weights. Four and seven waves at
78 GB/s per SM give 11.76 and 20.58 µs, or 6.30× and 6.83×
below measured time. For cold inputs, FP32 activation reads and
writes, half attention inputs and four FP32 conditioning vectors
shared by five samples total 1,689.6 bytes per row. At 1,949 GB/s
that would take 27.74 and 48.55 µs. Caching can reduce those
transfers.

In paired full folds against dec77e0d, diffusion saved 5.50,
5.25, 10.75, 13.85 and 11.00 ms at 600 through 1,400 tokens.
The corresponding modes were approximate 8-bit, default 8-bit,
default 8-bit, default 16-bit and approximate 8-bit. At 400
tokens approximate 16-bit saved 4.55 ms. At 200 approximate
8-bit cost 0.05 ms more. Each pair used two resident workers,
one warmup per worker and two timed calls per arm in reversed
order.

The independent OpenBind-0 sweep below reports wall milliseconds
on the 350 W H100 PCIe versus 28175e1d. It uses seed 1, three
recycles, 200 steps, five samples and 1,024 MSA rows per pass.
Each entry averages resident requests two and three.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 436.65 | 485.41 | 423.54 | 483.16 |
| 400 | 1643.77 | 955.28 | 1100.00 | 910.54 | 1077.53 |
| 600 | 3106.51 | 1724.45 | 1967.81 | 1547.48 | 1865.61 |
| 800 | 5164.52 | 2807.57 | 3196.94 | 2439.20 | 3018.18 |
| 1000 | 7938.60 | 4119.44 | 4718.06 | 3509.44 | 4377.83 |
| 1200 | 11492.65 | 5901.54 | 6787.51 | 4946.24 | 6254.97 |
| 1400 | 16152.59 | 8041.13 | 9387.11 | 6545.39 | 8621.70 |
| Geomean | 1.0000× | 1.8240× | 1.5950× | 2.0654× | 1.6835× |

All 532 OpenBind-0 files matched dec77e0d. At 800 the 8-bit
wall times rose by 26.66 ms in default and 9.83 ms in approximate
mode in this sweep despite the kernel savings. At 400 the
previous sweep had slow calls, so its improvement here includes
timing variation. The AF3 recheck matched all 380 files at 600
through 1,400 tokens in four modes. The 692-token ATP audit
matched all 123 files across eight seeds. AF3, AF2 and EF2 gates
passed.

### Two resident blocks for atom QKV

Adapted Fable and WARP's 8d6a71ff projection for FP32 residuals
on the 114-SM H100 PCIe. The 64-row kernel uses 256 threads and
114,752 bytes of dynamic shared memory. Two blocks fit on an SM.
Each warpgroup uses a single FP32 accumulator array. The first
products read the normalized query input and produce Q and G.
After both groups finish reading that input, one group uses its
storage to stage output rows. The other group has a dedicated
16 KiB tile. The same weight slots then serve K and V.

For five samples, a warp's eight rows cover up to three atom
positions. Load the conditioning once per position. When there
is a previous residual, delay loading the key scale and shift until
after applying that residual. Keep the existing transposed short
paths. The new path uses the 64-row grouping rules for 18,560
through 57,600 rows, including a possible 32-row tail. Set
`AF3_ATOM_2XQ=0` to restore one block per SM.

Reproduce the two comparisons with six rotating input sets.
Use `qkv2` for the one-block 64-row control and `qkv2t` for the
transposed 80-row control. Path 0 takes pre-normalized inputs.
Paths 1 and 6 update the residual with and without a mask.
Path 7 follows an FFN that already updated the residual.

```bash
export ATOM_LOCK=/tmp/cf-lock
ATOM_GROUP=qkv2 bash dev/probes/atom_tiles.sh
ATOM_GROUP=qkv2t bash dev/probes/atom_tiles.sh 24000 32000 56000
ATOM_CHECK=1 bash dev/probes/atom_tiles.sh 8000 16000 18400 18560 18720 24000 32000 40000 48000 56000 56480 57600 57760
```

All 104 boundary checks matched. On path 7 at 32,000 and
56,000 rows, the grouped control took 55.91 and 92.43 µs.
The two-block kernel took 47.04 and 74.63 µs. With the masked
residual at 32,000 rows it was slower, 70.77 versus 68.15 µs.
The five-sample FFN normally completes the residual first in
that range. On short inputs, forcing the two-block path at
8,000 rows took 11.99 µs on path 7 versus 10.13 µs transposed.

CUPTI on approximate 8-bit OpenBind-0 showed 400 pre-normalized
and 800 ordinary launches per fold in this band. The two variants
use 111 and 126 registers per thread with no local memory. At
800 tokens the medians went from 45.95 and 59.58 µs to 40.18
and 49.38 µs. At 1,400 they went from 74.45 and 104.87 µs to
60.53 and 82.05 µs. Summed kernel time per fold went from
66.31 to 55.74 ms and from 115.04 to 90.28 ms, respectively.

For 32,000 and 56,000 rows, four 128 by 128 projections per row
at 743 TFLOP/s give compute floors of 5.65 and 9.88 µs.
Each 64-row block loads 128 KiB of weights. The busiest SM
loads five or eight sets at 78 GB/s, giving 8.40 and 13.44 µs.
Pre-normalized medians are 4.78× and 4.50× those bounds.
Ordinary medians are 5.88× and 6.10×. Cold inputs and outputs
at 1,536 bytes per row would take 25.22 and 44.13 µs at
1,949 GB/s. Four additional FP32 conditioning vectors per five
rows raise that estimate to 31.94 and 55.90 µs for the ordinary
path. Cache hits can reduce this traffic.

Paired OpenBind-0 folds against 838e8f48 used two resident
workers, one warmup each and two timed calls per arm in reversed
order. Positive values mean time saved. Variation in trunk time
can outweigh the diffusion gain, especially at 800 and 1,200.

| Tokens | Mode | Diffusion ms saved | Wall ms saved |
|---:|---|---:|---:|
| 600 | Approx 8-bit | 6.60 | 8.45 |
| 800 | Default 8-bit | 8.30 | -4.44 |
| 1000 | Default 8-bit | 8.70 | 9.96 |
| 1200 | Default 16-bit | 14.80 | 0.14 |
| 1400 | Approx 8-bit | 10.70 | 8.47 |

The independent sweep uses the same OpenBind-0 setup as above
on H100 PCIe at 350 W. Wall times in milliseconds average resident
requests two and three against 28175e1d. Each fold uses seed 1,
three recycles, 200 steps, five samples and 1,024 MSA rows.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 436.66 | 484.09 | 428.69 | 484.50 |
| 400 | 1643.77 | 952.96 | 1102.34 | 909.40 | 1081.51 |
| 600 | 3106.51 | 1718.56 | 1958.25 | 1542.65 | 1863.55 |
| 800 | 5164.52 | 2771.81 | 3183.83 | 2436.54 | 3006.55 |
| 1000 | 7938.60 | 4104.21 | 4713.31 | 3499.57 | 4366.69 |
| 1200 | 11492.65 | 5886.30 | 6780.39 | 4936.39 | 6243.32 |
| 1400 | 16152.59 | 8025.56 | 9375.12 | 6559.23 | 8594.88 |
| Geomean | 1.0000× | 1.8310× | 1.5980× | 2.0643× | 1.6849× |

Against 838e8f48 the default geomeans improved by 0.38% and
0.18%. Approximate 8-bit slipped by 0.06% and approximate
16-bit gained 0.09%. Both changes are small compared with
individual run variation. All 532 OpenBind-0 output hashes
matched 838e8f48. The 20 AF3 cases at 600 through 1,400 tokens
matched all 380 reference hashes from 9088b383. AF3, AF2 and
EF2 gates passed. The eight-seed ATP check matched all 123
structure and confidence files.

### Consecutive atom key windows and BF16 bias

WARP pointed out that individual windows can be consecutive even
when the stride between windows changes. On load, check every
index and mask element and bound each 128-key interval against the
sample pitch. Use the existing gather for the entire input if any
check fails. All 1,400 OpenBind-0 windows and 1,407 AF3 windows
in our seven-length sweeps passed. Five-sample attention on the
114-SM H100 can then derive each key from one base per window.
Keep separate asynchronous K and V copy groups. The final window
can start at an unaligned row.

On eligible OpenBind-0 protein jobs with `--approx`, store four
bias values in eight bytes and expand them in registers. BF16
keeps the large mask offsets finite. FP16 overflows on the
billion-scale terms. The dot products and softmax remain FP32.
The original allocation is retained and the copy size is halved.
Set `AF3_DISABLE_ATOM_BF=1` for the FP32 bias control or
`AF3_DISABLE_WINDOWS=1` to disable both changes.

The window probe feeds values exactly representable in BF16.
It compares the new kernels against the original gather, including
a final base three rows before the last possible start. The
masked test exercises the generic kernels with invalid indices.

```bash
ATOM_WINDOW=1 bash dev/probes/atom_attention.sh 50 100 150 200 250 300 350
ATOM_MASK_TEST=1 bash dev/probes/atom_attention.sh 50 150 350
```

All ten shapes matched. A separate probe with four 32 by 64
SW64 tensor copies took 65.46 µs at 56,000 rows versus 66.63 µs
for consecutive copies with FP32 bias. At 8,000 rows it took
10.27 versus 10.22 µs. Kept the simpler copy path.

CUPTI on approximate 8-bit OpenBind-0 measured 1,200 five-sample
attention calls per fold. At 800 and 1,400 tokens, summed time
went from 68.59 to 62.49 ms and from 107.72 to 96.43 ms.
Median launches took 45.06 and 78.47 µs. For cold inputs, count
1,024 bytes per row for Q/G/K/V once, 204.8 bytes for the bias
shared over five samples, and 256 output bytes. At 1,949 GB/s
read and 1,986 GB/s write the estimates are 24.30 and 42.53 µs.
Both medians are about 1.85× those estimates. Cache reuse and
rereading overlapping windows affect the actual byte count.

Paired folds against f8a4e5f2 used two resident workers with
one warmup and two timed calls per arm in reversed order.
Positive values mean time saved. The default pairs show no
consistent full-fold gain.

| Tokens | Mode | Diffusion ms saved | Wall ms saved |
|---:|---|---:|---:|
| 200 | Approx 8-bit | 4.65 | 0.89 |
| 400 | Approx 8-bit | 3.05 | 0.57 |
| 600 | Approx 16-bit | 5.50 | 6.41 |
| 800 | Approx 8-bit | 13.85 | 17.08 |
| 1000 | Default 8-bit | -0.75 | -2.52 |
| 1200 | Default 16-bit | 5.75 | -10.58 |
| 1400 | Approx 8-bit | 7.45 | 18.39 |

Independent OpenBind-0 sweep on H100 PCIe at 350 W. Wall
milliseconds average resident requests two and three versus
28175e1d. Seed 1, three recycles, 200 steps, five samples,
1,024 MSA rows.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 435.74 | 484.19 | 427.67 | 481.03 |
| 400 | 1643.77 | 952.74 | 1099.08 | 916.57 | 1075.44 |
| 600 | 3106.51 | 1717.35 | 1954.44 | 1574.54 | 1855.84 |
| 800 | 5164.52 | 2769.29 | 3186.32 | 2418.32 | 2997.48 |
| 1000 | 7938.60 | 4110.22 | 4716.11 | 3470.51 | 4362.99 |
| 1200 | 11492.65 | 5866.13 | 6787.36 | 4878.62 | 6232.75 |
| 1400 | 16152.59 | 8027.51 | 9383.27 | 6520.18 | 8584.43 |
| Geomean | 1.0000× | 1.8325× | 1.5983× | 2.0665× | 1.6906× |

Relative to f8a4e5f2, default gains of 0.08% and 0.02% are
within timing variation. Approximate 8-bit gained 0.11% despite
slower 400 and 600 cases. Approximate 16-bit gained 0.34% and
improved at every length.

All 266 default OB0 hashes and 380 AF3 hashes matched. Disabling
BF16 alone restored all 76 approximate OB0 hashes at 800 and
1,400 in both precisions. With BF16 enabled, mean chain pLDDT
changed by −0.173 to +0.215 across the 14 approximate cases.
The largest individual logged sample pLDDT change was 1.23.
The best sample changed at 400 and 1,000 in approximate 8-bit
and 800 in approximate 16-bit. AF3, AF2 and EF2 gates passed.
The eight-seed ATP run matched all 123 structure and confidence
files. Ligand inputs use the fallback and do not test BF16.

### Mixed precision in the 144-row token projection

The earlier hybrid projection uses a single wave of independent
Q/K and V/gate blocks. For larger inputs the work spans several
waves. Fable and WARP use a persistent mixed grid on SXM. Here
the PCIe grid uses the same 144 by 192 tile as our FP16 control,
with no scheduling table. Both paths compute W times X transposed,
accumulate in FP32, transpose through shared memory and write
ordinary half QKVG. Token attention reads the same layout.

Keep Q/K operands in half. The normalization writes a second view
of its affine result in E4M3 scaled by 16 for V/gate. The V/gate
weights use a cached power-of-two scale. The first transformer
block retains its previous half projection. This change only runs
on eligible 114-SM OpenBind-0 protein inputs with five samples,
FP8 enabled, `--approx`, compact residuals, and 14, 21, 35, 42
or 49 row tiles. Use `AF3_DISABLE_MIX144=1` for the previous path.
The 200 and 800 token fixtures use other schedules.

Each block has one producer warpgroup and three consumers. The
first weight transfer overlaps residual normalization. A panel
has 128 bytes per row in either format, covering 64 half or 128
E4M3 channels. The four-stage ring and output tile use 227,456
dynamic shared bytes. The kernel uses 128 registers per thread
and no local memory. Q/K consume twelve panels per tile and
V/gate consume six. Keep the barrier phases continuous across
both products. V/gate tiles can start in slot zero or two.

Each product has eight column tiles per row tile. For block b
of 112, take Q/K tiles starting at b and V/gate tiles starting
at 111 − b, both with stride 112. With 21 row tiles, each side
has 168 tiles. Half the blocks take two Q/K and one V/gate tile.
The others take one Q/K and two V/gate tiles. No block has two
of both. The same rule works for the seven-wave 1,400 case.

The probe rotates 24 sets of inputs and weights and checks the
output bytes and guard region against cuBLAS on small binary
fractions representable in both formats. Conversion happens
before timing. Full folds include conversion.

```bash
nvcc -arch=sm_90a -O2 --use_fast_math -std=c++17 -DPROBE_QKV144 -DPROBE_MIX144 dev/probes/dgemm90.cu -lcuda -lcublas -o /tmp/qkv144
for m in 1888 2000 3008 4000 5008 6000 7008
do
  /tmp/qkv144 "$m" 3072 768
done
```

All seven probes matched. In microseconds per projection on PCIe,

| Rows | cuBLAS | FP16 144 | Mixed 144 |
|---:|---:|---:|---:|
| 1888 | 22.88 | 19.91 | 16.77 |
| 2000 | 21.52 | 20.22 | 17.12 |
| 3008 | 30.57 | 30.07 | 25.86 |
| 4000 | 43.90 | 40.64 | 32.34 |
| 5008 | 54.04 | 50.66 | 43.46 |
| 6000 | 65.57 | 61.96 | 51.17 |
| 7008 | 75.12 | 68.76 | 58.90 |

At 600 and 1,400 tokens, each product issues twice the padded
row count times 1,536 times 768 FLOPs. At 743 and 1,407 TFLOP/s
for half and E4M3 respectively, the combined compute floors are
14.60 and 34.00 µs. Cold traffic for both activation views,
both weight sets and half output at 1,949 GB/s read and
1,986 GB/s write gives 14.68 and 31.78 µs. CUPTI medians in
production were 30.46 and 69.25 µs, 2.09× and 2.04× the compute
floors. The half medians were 36.58 and 83.91 µs. Including
the unchanged first block, projection time per fold went from
177.50 to 149.50 ms and from 403.15 to 335.41 ms. Normalization
for the 4,600 mixed launches cost an extra 7.98 and 11.37 ms.

Paired approximate 8-bit folds against 831c0d2f used two resident
workers with one warmup each and two timed requests per arm in
reversed order. At 800 the dispatch is unchanged and the small
difference is run variation.

| Tokens | Diffusion ms saved | Wall ms saved |
|---:|---:|---:|
| 400 | 21.75 | 22.17 |
| 600 | 29.80 | 29.70 |
| 800 | -0.70 | 5.44 |
| 1000 | 44.65 | 45.71 |
| 1200 | 57.50 | 69.59 |
| 1400 | 58.70 | 63.50 |

On 600 and 1,000 tokens, eight paired seeds with five samples
each changed mean chain pLDDT by +0.078 and +0.109. Standard
errors of the paired differences were 0.060 and 0.035. Baseline
standard deviations across seeds were 0.332 and 0.369. Mean
pTM and ipTM changes from rounded sample summaries were within
0.001. No new V/gate input or weight bytes hit the E4M3 ceiling
at 600, 1,000 or 1,400 tokens.

Independent sweep on H100 PCIe at 350 W. Wall milliseconds
average resident requests two and three versus 28175e1d. Seed 1,
three recycles, 200 steps, five samples and 1,024 MSA rows.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 435.63 | 486.20 | 427.81 | 483.38 |
| 400 | 1643.77 | 955.26 | 1100.25 | 895.10 | 1077.52 |
| 600 | 3106.51 | 1715.62 | 1956.03 | 1499.29 | 1853.27 |
| 800 | 5164.52 | 2768.70 | 3187.82 | 2421.54 | 3000.38 |
| 1000 | 7938.60 | 4107.50 | 4714.85 | 3437.12 | 4361.12 |
| 1200 | 11492.65 | 5884.92 | 6776.73 | 4864.27 | 6236.59 |
| 1400 | 16152.59 | 8038.15 | 9375.27 | 6503.08 | 8584.26 |
| Geomean | 1.0000× | 1.8312× | 1.5974× | 2.0922× | 1.6891× |

Approximate 8-bit improved 1.24% against 831c0d2f. The 600
baseline had an unusually slow wall time. Prefer the paired
measurements for attribution. All other modes moved by less
than 0.1% and use the same arithmetic as before. All 437 OB0
hashes outside the five affected cases and all 380 AF3 hashes
matched. On the five changed cases mean chain pLDDT moved by
+0.044 to +0.318. The best sample changed at 1,000 tokens.
AF3, AF2 and EF2 gates passed. The ATP fallback matched all 123
structure and confidence files over eight seeds.

### Four mixed waves and aligned normalization stores

At 800 tokens, 4,000 rows take 28 tiles of 144. Each projection
has 224 tiles, exactly two per resident block. Keep the 192-row
FP16 path for the first block and use the mixed projection for
the following 23. This adds the 28-tile band to approximate 8-bit
OpenBind-0 without changing the half-only dispatch. Disable just
this band with `AF3_DISABLE_MIX28=1`.

The dual normalization writer reads eight adjacent channels in
one 16-byte load per operand. Each lane stores the BF16 residual,
eight FP16 Q/K inputs and eight E4M3 V/gate inputs. Both outputs
come directly from the same FP32 affine result. The first pair
of four-channel sums is local. The subsequent XOR reductions
preserve the previous addition order. Keep the two separate
four-channel spans if either conditioning stride is unaligned
or `AF3_DISABLE_MIX_WIDE=1` is set.

```bash
bash dev/probes/sample_norm.sh --mixed
bash dev/probes/sample_norm.sh --compact 400 600 800
bash dev/probes/sample_norm.sh 200 400
```

At 400 through 1,400 tokens in steps of 200, all three buffers
matched after each of 24 updates, alternating device offsets
and direct addresses. The compiled writer uses 32 registers and
no local memory. At 400 and 1,400 the medians in production
fell from 7.87 and 24.70 µs to 6.62 and 23.17 µs. Over 4,600
calls they saved 5.77 and 7.16 ms. Count four bytes per channel
for the update and old state, six conditioning bytes shared over
five samples and five output bytes. At 1,949 GB/s read and 1,986
GB/s write, cold transfers would take 7.97 and 27.88 µs.
Both medians are 83% of that cold estimate. Some inputs are
already cached from preceding operations.

At 800 the 4,600 mixed launches took 38.50 µs each at the
median, versus 46.05 µs for the old all-half projection.
At 743 and 1,407 TFLOP/s the combined compute floor is 19.41 µs,
or 1.98× below the new median. Including the 200 first blocks,
the projection time went from 221.72 to 187.31 ms. Writing the
additional E4M3 input raised normalization from 52.46 to 54.52 ms.

Paired approximate 8-bit folds against 5ddbcb75 used one warmup
and two timed calls per resident worker with the order reversed.
Positive entries indicate savings.

| Tokens | Diffusion ms saved | Wall ms saved |
|---:|---:|---:|
| 400 | 5.35 | 5.29 |
| 600 | 14.40 | 13.85 |
| 800 | 36.55 | 40.03 |
| 1000 | 5.15 | 5.73 |
| 1200 | 5.25 | 2.64 |
| 1400 | 1.65 | 2.57 |

Independent wall times at 600, 1,000 and 1,200 were slower.
Two repeats at 600 with the same executable toggling only
the writer saved 4.39 and 2.59 ms wall with four measured
requests per arm. At 800 the same test saved 1.75 ms.
Disabling the new band at 800 restored the old hashes.
Disabling only the writer at 400, 800 and 1,400 preserved
the corresponding wide outputs.

At 800, eight paired seeds of five samples each changed mean
chain pLDDT by +0.068 with standard error 0.037. The old
seed-to-seed standard deviation was 0.373. Rounded pTM and
ipTM summaries changed by +0.001 and +0.00025 on average.
No V/gate input or weight bytes hit the E4M3 ceiling.

The independent OpenBind-0 sweep on H100 PCIe at 350 W averages
wall milliseconds of resident requests two and three against
28175e1d. Seed 1, three recycles, 200 steps, five samples,
1,024 MSA rows.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 436.72 | 486.12 | 427.66 | 482.04 |
| 400 | 1643.77 | 952.46 | 1099.77 | 888.87 | 1075.64 |
| 600 | 3106.51 | 1714.82 | 1954.13 | 1512.62 | 1853.21 |
| 800 | 5164.52 | 2771.03 | 3185.00 | 2370.92 | 3002.30 |
| 1000 | 7938.60 | 4109.84 | 4717.13 | 3455.79 | 4359.68 |
| 1200 | 11492.65 | 5898.16 | 6815.45 | 4866.89 | 6246.45 |
| 1400 | 16152.59 | 8040.99 | 9384.98 | 6484.29 | 8604.36 |
| Geomean | 1.0000× | 1.8304× | 1.5963× | 2.0971× | 1.6891× |

Approximate 8-bit gained 0.24% over 5ddbcb75 in the seven-length
sweep. Only the 800-token case in that mode changed outputs.
Mean chain pLDDT there increased 0.106 and the top-ranked sample
remained sample 3. The other 513 OB0 hashes and all 380 AF3 hashes
matched. AF3, AF2 and EF2 gates passed. The ATP fallback matched
all 123 structure and confidence files over eight seeds.

### Short FP8 projections in 108 blocks

Adapt NEON X117 (982077f9) to the ASTRA projection kernels on
114 SMs. For five samples with 897–1,008 padded rows, launch nine
112-row tiles by twelve channel groups. Use six stages at K=768
and nine at K=1536. At 1,825–2,016 rows the output projection
uses eighteen row tiles by six channel groups. Keep its explicit
FP32 additions after each 128-channel panel. All three grids
leave six SMs idle. Set `AF3_DISABLE_FP8_112=1` for the previous
dispatch. The 16-bit paths are unchanged.

```bash
bash dev/probes/dgemm90_fp8.sh 200 201 365 400 403 404 522
PROJ_STRESS=1 bash dev/probes/dgemm90_fp8.sh 200 400 403
```

With 24 rotating address pairs, 1,008-row OUT and DOWN went
from 4.48 and 5.46 µs to 4.01 and 5.22 µs. At 2,000 rows,
OUT went from 6.21 to 5.92 µs. Two live fragments caused
C7511 and took 6.5 µs. Keep cuBLASLt for DOWN at 2,000 rows.
Six stages with explicit panel additions took 8.70–8.93 µs
against 8.57–8.80 µs for cuBLASLt in three repeats.

Production CUPTI traces of approximate 8-bit OpenBind-0 showed
4,800 calls of each selected kernel per fold. At 200 tokens,
OUT and DOWN together fell from 53.94 to 50.80 ms. At 400,
OUT fell from 35.80 to 34.33 ms.

Paired folds against 947e41a9 used one warmup per resident
worker, then four timed calls per arm in ABBA and BAAB order.
All paired outputs matched.

| Tokens | Mode | Before ms | After ms | Diffusion ms saved | Wall ms saved |
|---:|---|---:|---:|---:|---:|
| 200 | 8-bit | 424.22 | 420.26 | 3.30 | 3.96 |
| 400 | 8-bit | 928.50 | 925.77 | 0.77 | 2.74 |
| 200 | Approx 8-bit | 410.51 | 407.19 | 4.43 | 3.32 |
| 400 | Approx 8-bit | 868.28 | 866.46 | 0.50 | 1.81 |

With the same binary toggling only the dispatch, 200 tokens
saved 2.57 ms default and 2.07 ms approximate over four pairs.
At 400, two batches of 16 pairs reversed the worker startup
and request order. Default saved 1.28 and 1.25 ms wall.
Approximate saved −1.00 and −0.30 ms wall, with standard errors
of 0.47 and 2.96 ms. Its diffusion savings averaged 0.78 ms
across both batches. Treat the approximate wall result at 400
as inconclusive. Keep the shared dispatch for the measured
projection savings and the repeatable default improvement.

Independent wall times below average resident requests two and
three on H100 PCIe at 350 W against 28175e1d. OpenBind-0 used
seed 1, three recycles, 200 steps, five samples and 1,024 MSA rows.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 430.63 | 485.56 | 419.12 | 479.91 |
| 400 | 1643.77 | 949.82 | 1100.47 | 875.13 | 1072.55 |
| 600 | 3106.51 | 1711.18 | 1958.73 | 1493.95 | 1849.49 |
| 800 | 5164.52 | 2767.61 | 3186.53 | 2359.77 | 2989.65 |
| 1000 | 7938.60 | 4103.46 | 4735.53 | 3412.81 | 4373.26 |
| 1200 | 11492.65 | 5883.46 | 6780.60 | 4832.53 | 6223.50 |
| 1400 | 16152.59 | 8028.88 | 9373.77 | 6452.25 | 8585.82 |
| Geomean | 1.0000× | 1.8371× | 1.5964× | 2.1204× | 1.6931× |

Across all seven lengths and four modes, all 532 OpenBind-0
hashes matched 947e41a9 and all 532 AF3 hashes matched 9088b383.
AF3, AF2 and EF2 gates passed. The ATP fallback matched all 123
structure and confidence files over eight seeds. The dispatch
changed only at 200 and 400 in the FP8 sweep. Variation at other
lengths also contributes to the measured geometric means.

Using in-process fold totals for both main and this build, the
geometric means were 1.8273× and 1.5851× by default, 2.1136×
and 1.6831× with approximate math, in 8-bit and 16-bit order.
NEON and WARP use this timer. At 1,400 tokens approximate 8-bit
took 6,368.95 ms in process and 6,452.25 ms wall here.

### One 48-channel value transfer for six-group token attention

With five samples and 16 heads on a 114-SM H100, a block
computes either two samples by three query tiles or three samples
by two query tiles. The host now supplies a work list shared by
all heads. At seven query tiles six blocks per head cover 35
sample/query pairs with one unused slot.

At 16 and 22 query tiles, each full group of six takes five
blocks. Two process the first two samples with three queries
each. Three more cover the other three samples two queries
at a time. The final four query tiles take four blocks, two
of which use four active consumer groups. Inactive groups
still participate in the stage barriers.

| Tokens | Query tiles | Blocks per head | Grid | Waves |
|---|---:|---:|---:|---:|
| 385–448 | 7 | 6 | 96 | 1 |
| 961–1,024 | 16 | 14 | 224 | 2 |
| 1,345–1,400 | 22 | 19 | 304 | 3 |

Keep the two 32+16 key transfers. For each value tile, a single
TMA load transfers 48 half channels with a 128-byte shared stride.
The barrier still counts 6 KiB per value tile, while the shared
layout reserves 8 KiB. Three 58 KiB stages plus 36 KiB for queries
use 210 KiB before barriers and alignment. Padding both K and V
would need 228 KiB before barriers, above the 227 KiB limit.

Prepare all probability fragments before one warpgroup fence.
Each panel of 16 keys now uses one m64n48k16 WGMMA with FP32
accumulation. The six-group kernel has its own V tensor map.
The split build preserves its grid-constant parameter qualifier.

At 400 tokens the initial seven-tile prototype used the existing
device-side work assignment. The isolated time in µs below averages two medians
in reverse launch order. Each median covers nine timed batches
of 200 launches after a warmup. The control is af2ce1a5.

| Mode | Control | Wide V | Wide V and one fence |
|---|---:|---:|---:|
| 8-bit | 17.06 | 16.62 | 16.62 |
| 16-bit | 17.40 | 16.85 | 16.92 |
| Approx 8-bit | 15.43 | 14.60 | 14.43 |
| Approx 16-bit | 15.64 | 14.72 | 14.69 |

At 743 TFLOP/s, the two 48-channel products for 80 sample-head
pairs, 448 padded queries and 400 keys give a 3.70 µs tensor floor.
The isolated approximate 8-bit result is 3.90× that floor including
softmax and gating. All 16 variants of this prototype compiled without spills.
All 256 output comparisons against the original six-group kernel
matched.

A separate four-warp loader for Q, bias, K and V spilled registers
and regressed by about 2 µs. At 200 tokens, consolidating fences
alone cost time in three of four modes. Neither change is enabled.

For the final layout, the table gives isolated µs before and
after in ABBA order. Each entry averages two medians of nine
64-launch batches at the same precision. Output bytes matched
the original production path for all four modes. The two
default 16-key tail variants used eight bytes of stack per
thread. The other fourteen variants used none.

| Tokens | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|
| 400 | 17.32 → 17.23 | 17.56 → 17.20 | 15.60 → 14.43 | 15.88 → 14.60 |
| 1000 | 84.34 → 76.17 | 77.13 → 68.62 | 81.52 → 70.64 | 82.30 → 70.46 |
| 1400 | 153.22 → 143.34 | 153.56 → 138.90 | 148.37 → 125.62 | 150.88 → 127.87 |

The tensor floors for 1,000 and 1,400 are 21.34 and 40.98 µs
using 64-row query tiles and keys rounded up to 16. Approximate
8-bit takes 3.31× and 3.07× those floors. Grid X walks the work
list within one head. Varying the head first cost about 13 µs
at 1,400 in the prototype. The tests at 600, 800 and 1,200
showed no consistent advantage. Keep the two-query path there.

Run `bash dev/probes/tok112.sh --six` to compare the final
schedule against the two-query path at all 184 lengths and in
all four modes. The probe checks the size and SHA-256 digest
of the full output stream. Both matched. The default probe and
`--paired` passed as well. Set `AF3_DISABLE_TOK6=1` for the
two-query control.

CUPTI traces for approximate 8-bit showed 4,800 token attention
launches and 4,600 mixed projections per fold. Programmatic
dependent launch allows attention to start before the projection
finishes. For the 23 mixed blocks in each step, measure from the
projection start through attention completion. The table shows
medians in µs and the total saving per fold over those 4,600
pairs, averaged across two warm folds.

| Tokens | Previous µs | New µs | New overlap µs | Saved ms |
|---|---:|---:|---:|---:|
| 400 | 39.30 | 38.34 | 17.54 | 4.36 |
| 1000 | 125.67 | 122.08 | 46.47 | 14.98 |
| 1400 | 202.43 | 199.48 | 64.77 | 14.15 |

Paired production wall times at the three affected lengths used
two resident workers, one warmup each, then ABBA or BAAB.
Positive numbers indicate milliseconds saved versus af2ce1a5.

| Tokens | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|
| 400 | 0.65 | 1.87 | −4.60 | 3.33 |
| 1000 | 10.82 | −2.08 | 11.83 | 13.83 |
| 1400 | 9.88 | 4.83 | 18.28 | 14.70 |

Repeating the two losses with reversed worker startup order and
eight calls per arm gave −3.83 ms at 400 in approximate 8-bit
and −3.77 ms at 1,000 in default 16-bit. All paired hashes matched.

Independent OpenBind-0 wall times in ms average requests two and
three against 28175e1d on H100 PCIe at 350 W. Seed 1, three
recycles, 200 steps, five samples and 1,024 MSA rows.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 432.87 | 485.34 | 417.13 | 479.76 |
| 400 | 1643.77 | 950.46 | 1099.66 | 874.34 | 1072.83 |
| 600 | 3106.51 | 1713.18 | 1957.16 | 1508.13 | 1884.95 |
| 800 | 5164.52 | 2766.55 | 3185.57 | 2383.27 | 2997.99 |
| 1000 | 7938.60 | 4098.17 | 4727.75 | 3429.69 | 4342.76 |
| 1200 | 11492.65 | 5877.53 | 6779.75 | 4861.86 | 6227.92 |
| 1400 | 16152.59 | 8021.90 | 9371.53 | 6450.03 | 8562.03 |
| Geomean | 1.0000× | 1.8362× | 1.5973× | 2.1131× | 1.6900× |

At 1,400 all four wall times improved in both paired and
independent measurements. Across the seven lengths the geometric
means changed by −0.05%, +0.06%, −0.35% and −0.18% in table order
relative to af2ce1a5. This is a length-specific gain. The two
paired regressions above were slightly faster in the independent
sweep. Other lengths, including 600 and 800, varied even where
the dispatch did not change.

The corresponding speedups using logged fold totals were 1.8266×,
1.5871×, 2.1063× and 1.6785×. All 532 OpenBind-0 hashes matched
af2ce1a5 and all 532 AF3 hashes matched 9088b383. AF3, AF2 and
EF2 gates passed. The ATP fallback matched all 123 structure and
confidence files over eight seeds.

### Share decoder conditioning across five samples

Each atom has 128 channels. A warp handles the four channels per lane
needed for the decoder skip addition and normalization. Give the
five samples of one atom to five warps in the same CTA. They read
the same atom index, masks and normalization parameters. Each warp
still writes its own sample's residual, query and key. This schedule
uses the protein path on the 114-SM H100 and keeps the original
ordering for other sample counts. NEON X118 uses a related grid
with separate CTAs for each sample.

The encoder also adopts NEON's idea of producing the FP16 input
for atom aggregation in the last FFN. Both epilogues convert after
the final update and mask. The decoder still receives the FP32 skip.
If no fused block wrote the half buffer, the original conversion
runs. No precision mode or arithmetic changed.

Check the masked and unmasked writes against an independent conversion
of the FP32 result for both row counts at each length.

```bash
ATOM_CHAIN=1 ATOM_FINISH=1 ATOM_ROTATE=1 bash dev/probes/atom_tiles.sh \
  8000 8160 16000 16160 24000 24160 32000 32160 \
  40000 40160 48000 48160 56000 56160
```

All 56 encoder and decoder checks passed. In a separate replay
test the five-warp decoder kernel took 66.8 vs 100.8 µs at 56,000
rows, but 26.4 vs 23.0 µs at 24,000 rows. In the last warm
OpenBind-0 FP8 approximate trace, the time attributed to the skip
kernel across 199 step graphs, scaled to 200, fell from 2.27 to
2.18 ms at 200 tokens, 10.83 to 7.90 ms at 800 and 22.80 to
13.07 ms at 1,400. The removed half conversion cost 0.66, 1.75
and 3.85 ms. The extra FFN work absorbed much of those savings at
the two larger sizes.

Alternating c7d4b60d and the combined build after one warm-up per
binary gave the following differences in ms. Positive means faster.
Each measurement used the mean of two calls per binary.

| Tokens | Mode | Diffusion saved | Fold total saved | Wall saved |
|---:|---|---:|---:|---:|
| 200 | 8-bit approx | −0.75 | −1.35 | −1.54 |
| 600 | 8-bit | 2.45 | 3.65 | 4.38 |
| 1000 | 16-bit | 5.70 | 4.90 | −13.56 |
| 1400 | 8-bit approx | 7.70 | 0.65 | 4.26 |
| 1400 | 16-bit approx | 9.35 | 2.70 | 1.80 |

These changes are small compared with run-to-run variation.
The 1,000-token case illustrates how request overhead can outweigh
a faster fold. The independent wall sweep below uses the same
28175e1d main reference as c7d4b60d.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 432.84 | 484.48 | 417.45 | 481.05 |
| 400 | 1643.77 | 963.60 | 1096.39 | 873.29 | 1069.71 |
| 600 | 3106.51 | 1712.71 | 1950.79 | 1500.20 | 1848.95 |
| 800 | 5164.52 | 2761.99 | 3179.69 | 2365.61 | 2989.32 |
| 1000 | 7938.60 | 4090.44 | 4702.29 | 3398.91 | 4328.32 |
| 1200 | 11492.65 | 5863.39 | 6772.81 | 4852.15 | 6212.79 |
| 1400 | 16152.59 | 8003.03 | 9370.87 | 6419.61 | 8539.70 |
| Geomean | 1.0000× | 1.8349× | 1.6011× | 2.1218× | 1.6975× |

Relative to c7d4b60d, wall geomeans changed by −0.07%, +0.23%,
+0.41% and +0.44% in table order. The largest default 8-bit
regression was at 400 tokens (950.46 to 963.60 ms). All four
1,400-token wall times decreased, by less than 1 ms in default
16-bit. Using logged fold totals the geomeans were 1.8257×,
1.5897×, 2.1152× and 1.6864×.

All 532 OpenBind-0 hashes matched c7d4b60d and all 532 AF3 hashes
matched the 9088b383 references. The eight-seed ATP fallback
matched all 123 files. AF3, AF2 and EF2 gates passed.

### Test BF16 triangle tiles in the same binary

Use the isolated triangle_lt sweep first. Then compare a candidate
against the tile actually selected by a resident worker. On Linux
with CUDA 12.8 the following probe compiles a small C++ shared
library without recompiling the model. The two workers share one
binary and one prepared input. Only those workers load the library.
Run one shape per invocation. Prepare the OpenBind-0 inputs using
`dev/astra/prepare_sweep.py --family openbind0`.

```bash
flock /tmp/cf-lock python3 dev/probes/triangle_pick.py \
  --binary ./cf-af3 --bundle "$HOME/.cache/localfold/af3am-openbind0" \
  --input "$inputs/800" --tile 421
```

This example restores the previous tile in arm B. For an older
binary with tile 421, request `--tile 29` instead. For AF3 set
`--family af3` and supply the matching bundle and input. Both
arms run in 16-bit mode. Add `--approx` to apply the flag to both.

The helper intercepts the BF16 triangle call with the same input
descriptor for both operands and 128 square planes. It queries the
same first 16 zero-workspace plans before graph capture. The worker
keeps those descriptors alive. The probe requires the requested
unsplit tile, identical dimensions, distinct selected tiles and
matching files for all ten requests. A plain strided batch outside
the Lt path cannot be tested this way. Cache warm-up uses one
request per worker. The timed order is ABBA BAAB, reversed with
`--reverse`. Positive saved time favors arm B.

On the PCIe H100, matrix width 800 uses input pitch 832 and
compact 800-wide output. NEON X118 suggested tile 29. Against
tile 421, three alternating tests on 3e828fc7 saved 6.88, 10.39
and 6.20 ms of default OpenBind-0 wall time. The 16-bit approximate
comparisons saved 0.02 and 3.47 ms. Default AF3 saved 14.23 ms.
At width 400, tile 330 lost 1.57 ms. At 1,008, tile 23 saved
10.65 ms then lost 17.33 ms. At 1,200 tile 201 lost 0.20 ms.
Only the default 800-wide preference changed. The previous unsplit plan
remains eligible when the library omits tile 29.

Both approximate AF3 comparisons were slower with tile 29, by
1.74 and 14.21 ms. Keep 421 for approximate jobs and include
the preference in the plan cache key. The server can then process
both modes in either order. The command above assumes a default
16-bit job. With `--approx`, request 29 to compare against 421.

CUDA events on the 800-wide BF16 contraction measured 344.22 µs
for tile 421 and 317.67 µs for tile 29 (median of five groups
of six calls). At 743 TFLOP/s, 2 × 128 × 800³ operations have
a 176.41 µs compute floor. The two plans took 1.95× and 1.80×
that time, respectively.

With separate production binaries and no probe loaded, the same
800-token default 16-bit OpenBind-0 comparison against 3e828fc7
went from 3,128.96 to 3,116.22 ms (0.41% lower wall time).
The trunk accounted for 10.32 ms of the 12.74 ms difference.
Two workers starting in opposite modes selected 29 for default
and 421 for approximate jobs. All 19 files matched their respective
references on each of ten mixed-mode requests.

OpenBind-0 wall time in ms on repeated 5CAJ crops, 1,024 MSA rows,
four passes, 200 steps, five samples and seed 1. Average calls two
and three per worker. Compare every mode against default main
28175e1d. The paired test above isolates the changed shape more
closely than these separate sweeps.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 431.50 | 484.42 | 418.18 | 480.30 |
| 400 | 1643.77 | 947.79 | 1097.10 | 874.39 | 1069.19 |
| 600 | 3106.51 | 1711.29 | 1955.86 | 1498.92 | 1850.96 |
| 800 | 5164.52 | 2762.60 | 3194.56 | 2363.93 | 2992.20 |
| 1000 | 7938.60 | 4095.28 | 4709.58 | 3397.95 | 4341.44 |
| 1200 | 11492.65 | 5872.18 | 6779.21 | 4835.61 | 6231.36 |
| 1400 | 16152.59 | 8028.22 | 9375.59 | 6423.35 | 8572.47 |
| Geomean | 1.0000× | 1.8387× | 1.5986× | 2.1223× | 1.6951× |

Against 3e828fc7 the wall geomeans changed by +0.21%, −0.15%,
+0.02% and −0.14% in table order. Logged fold totals gave 1.8290×,
1.5865×, 2.1159× and 1.6838× versus main. The 8-bit and approximate
paths retained their plans. In the separate sweeps, 800-token
default 16-bit wall time increased from 3,179.69 to 3,194.56 ms.
Reversing the paired production order to BAAB ABBA saved 2.77 ms
(3,179.19 to 3,176.42 ms). Both paired comparisons favored tile
29 by an average of 7.76 ms. The full sweep shows no measurable
overall improvement attributable to this change.

All 532 OpenBind-0 hashes matched 3e828fc7 and all 532 AF3 hashes
matched the 9088b383 references. The eight-seed ATP fallback
matched all 123 files. AF3, AF2 and EF2 gates passed.

### Overlap atom launches when the projection fits in one wave

NEON X118 showed a short-input gain from Hopper programmatic
dependent launch. On ASTRA, overlap three kernels during graph
capture for five-sample inputs with consecutive key windows on
the 114-SM H100 PCIe. At 46–57 subsets per sample the five samples
have 7,360–9,120 atom rows. The transposed 80-row kernel fits in
one wave here. At 400 tokens the two-wave trial showed no repeatable
benefit. The old attention kernel still handles larger inputs.

* Start QKV weight transfers before waiting for the residual.
* Start the window index and first pair bias loads before waiting
  for Q/G and K/V. Both inputs stay fixed throughout diffusion.
* In the feed-forward block, the producer stages weights while
  consumers load the fixed conditioning. Consumers wait before
  reading the attention result and residual.

The three atom bits of AF3_DIFF_PDL are 16 for QKV, 32 for
attention and 64 for the feed-forward block. Set AF3_DIFF_PDL=15
to serialize these launches while retaining the token path.
The default is 127. This control keeps the early attention loads
so it isolates the launch policy. To compare the early-load math
against a gather, run the following standalone probe. Its synthetic
bias values are exactly representable in BF16. It checks indexing
and output bytes, including an unaligned last window. It does
not measure launch overlap.

```bash
ATOM_WINDOW=1 ATOM_EARLY=1 bash dev/probes/atom_attention.sh 46 50 51 57 58
```

All five comparisons matched. A separate prototype shared 160
keys and values between two adjacent 128-key windows. At 200
tokens it won 4.2% with reused Q/K inputs and 1.7% rotating them.
With rotation it lost 2.2% at 400 and 1–3% at 600–1,400. The
five-block launch bound also spilled 28 bytes per thread.
Keep one window per block.

For 200-token approximate 8-bit OpenBind-0, CUPTI recorded 199
warm steps. Scaling to 200 steps, the projection, attention and
feed-forward chain took 46.76 ms before and 45.53 ms after.
Measure the difference between adjacent kernel end times so
overlap counts once. At 8,000 rows, six blocks per step and
743 TFLOP/s, the respective compute floors are 1.69, 0.85 and
2.96 ms. Count 2 × 128 × 512 operations per row for QKV and
gate, 4 × 128 × 128 for the two attention products and
2 × 128 × (128 + 3 × 256) for the projection and feed-forward
products. The combined chain is 8.27× its tensor-only floor.

Paired production binaries used a warm request each, then
BAAB ABBA ABBA BAAB, where A is 9166a4f8. At 200 tokens,
OpenBind-0 saved 1.15 ms in default 8-bit, 1.55 ms in approximate
8-bit and 1.59 ms in approximate 16-bit. Default 16-bit diffusion
saved 1.73 ms but wall time increased by 6.67 ms, including one
530.9 ms candidate call. Reversing the order saved 2.27 ms wall
and 0.80 ms diffusion. Both results include every timed call.

At 200 tokens, AF3 saved 2.21 ms in default 8-bit, 0.79 ms
in approximate 8-bit and 1.55 ms in approximate 16-bit. Default
16-bit was noisy. The first paired test lost 10.73 ms and two
reversed comparisons saved 2.66 and 0.74 ms. Treat the default
16-bit wall results for both models as inconclusive.

OpenBind-0 wall time in ms on repeated 5CAJ crops. Use four passes,
1,024 MSA rows, 200 steps, five samples and seed 1. Average calls
two and three and compare to default main 28175e1d. Of the seven
lengths, only 200 enters the new schedule.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 430.53 | 485.32 | 420.18 | 480.13 |
| 400 | 1643.77 | 959.05 | 1096.94 | 878.32 | 1073.42 |
| 600 | 3106.51 | 1714.47 | 1956.91 | 1508.29 | 1851.18 |
| 800 | 5164.52 | 2762.72 | 3165.19 | 2372.62 | 2990.02 |
| 1000 | 7938.60 | 4118.20 | 4697.85 | 3408.88 | 4336.69 |
| 1200 | 11492.65 | 5871.56 | 6774.14 | 4841.22 | 6217.46 |
| 1400 | 16152.59 | 8018.02 | 9367.89 | 6442.43 | 8557.61 |
| Geomean | 1.0000× | 1.8346× | 1.6011× | 2.1143× | 1.6956× |

Against 9166a4f8, wall geomeans changed by −0.22%, +0.16%,
−0.38% and +0.03% in table order. Using logged fold times,
speedups against main were 1.8273×, 1.5897×, 2.1076× and 1.6844×.
The independent 200-token sweep also varied by mode. Default 8-bit
and approximate 16-bit wall times fell by 0.97 and 0.17 ms.
Default 16-bit and approximate 8-bit increased by 0.90 and 2.00 ms.
The paired results support a small short-input gain. The full
sweep shows no consistent overall improvement.

All 532 OpenBind-0 hashes matched 9166a4f8 and all 532 AF3 hashes
matched the 9088b383 references. The eight-seed ATP fallback
matched all 123 files. AF3, AF2 and EF2 gates passed.

### Keep atom aggregation in FP32 for AF3 exact runs

WARP spotted a missing precision guard. In 895aeb6f, eligible AF3
protein inputs with five samples could convert encoder activations
to half even with `--exact`. OpenBind-0 already required fast mode.
Require ATOM_HALF before enabling atomAggregate16 for either family.

The regression check toggles AF3_DISABLE_AGGR16 on the same input.
Use the 200-token AF3 protein crop from the sweep. This diagnostic
uses seed 42, one pass, three diffusion steps and five samples.
The fast control needs to see differences so an ineligible input
cannot silently pass. The exact runs must agree in all 19 files.

```bash
python3 dev/astra/exact_aggregation.py --binary ./cf-af3 \
    --bundle "$HOME/.cache/localfold/af3am-af3" --input "$inputs/200"
```

On 895aeb6f, disabling half aggregation changed 17 fast files
and 13 exact files.
With the guard, 17 fast files and zero exact files changed.
At seed 1 with four passes, 200 steps and five samples, all 19
exact files matched the previous binary with half aggregation
disabled. This checks aggregation precision only.


### Synchronize atom QKV output stores within each warp

The 64-row projection uses two resident blocks per SM. A warp
writes 16 rows into shared memory and reloads exactly those rows
for vectorized global stores. The XOR permutation changes columns
within the same row. Use a warp barrier after staging and before
reusing that space for K/V. Keep the full CTA barrier before the
first store because both warpgroups read the query input.

In the rotating-input microbenchmark, the pre-normalized path at
24,000, 32,000, 40,000, 48,000 and 56,000 rows sped up by 1.9%,
1.6%, 1.8%, 0.9% and 0.9%. With the previous residual already
applied the gains were 0.4%, 0.1%, 1.0%, 0.5% and 0.1%.
At 32,000 rows, 2 × 32,000 × 128 × 512 operations at 743 TFLOP/s
give a 5.65 µs tensor floor. The two paths took 32.29 and 44.91 µs
(5.72× and 7.95× that floor). All 96 reference comparisons passed.

```bash
ATOM_CHECK=1 bash dev/probes/atom_tiles.sh 18400 18560 18720 24000 \
  24160 32000 40000 48000 56000 56480 57600 57760
```

The alternative of forcing AF3_AQKVT=80 on 895aeb6f increased
approximate 8-bit OpenBind-0 diffusion time by 2.65, 1.60, 9.65,
9.80 and 16.90 ms at 600–1,400 tokens. The full-tile variants
with warpgroup-local weight slots, 16-byte stores and early loads
also lost on pre-normalized inputs. Keep the two-block path.

Paired production comparisons used one warmup per worker and then
BAAB ABBA. Positive numbers favor the warp barriers. On approximate
8-bit OpenBind-0, the diffusion changes were +2.20, +1.10 and
+0.33 ms at 600, 800 and 1,200 tokens. Wall changes were +19.00,
+0.42 and −0.81 ms. The 600 control included a 1,548.2 ms call,
so the large wall difference overstates the GPU gain. At 800,
default 16-bit diffusion lost 3.62 ms and wall lost 2.56 ms.

For AF3 in ABBA BAAB order, approximate 8-bit at 600 and approximate
16-bit at 800 changed diffusion by +0.02 and −0.20 ms. Wall time
increased by 2.38 and 15.29 ms, respectively. The 800-token trunk
alone took 16.28 ms longer. In separate approximate 8-bit OpenBind-0
traces, mean QKV end-to-end intervals fell from 31.85 to 31.68 µs
at 600 and from 43.50 to 43.47 µs at 800. The evidence supports a
small isolated gain and no clear whole-model speedup.

OpenBind-0 wall time in ms on repeated 5CAJ crops. Use four passes,
1,024 MSA rows, 200 steps, five samples and seed 1. Average calls
two and three and compare to default main 28175e1d.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 431.39 | 483.36 | 418.01 | 478.94 |
| 400 | 1643.77 | 950.72 | 1098.57 | 873.81 | 1071.11 |
| 600 | 3106.51 | 1716.54 | 1954.30 | 1501.45 | 1854.48 |
| 800 | 5164.52 | 2765.96 | 3171.53 | 2404.13 | 2998.46 |
| 1000 | 7938.60 | 4094.67 | 4722.84 | 3426.17 | 4343.27 |
| 1200 | 11492.65 | 5873.61 | 6771.27 | 4833.43 | 6222.44 |
| 1400 | 16152.59 | 8006.09 | 9361.89 | 6424.81 | 8550.98 |
| Geomean | 1.0000× | 1.8375× | 1.6006× | 2.1146× | 1.6952× |

Against 895aeb6f, wall geomeans changed by +0.16%, −0.03%,
+0.01% and −0.02% in table order. Using logged fold times,
speedups against main were 1.8285×, 1.5904×, 2.1122× and 1.6834×.
All 532 fast OpenBind-0 hashes matched 895aeb6f and all 532 fast
AF3 hashes matched the 9088b383 references. The eight-seed ATP
fallback matched all 123 files. AF3, AF2 and EF2 gates passed.

### Fold the OpenBind-0 grid projections on the transposed V path

On a 114-SM H100, OpenBind-0 protein requests using 8-bit
`--approx` and scaled transposed V can reuse the folded row
projection above 800 tokens and the folded row-to-column projection
at 577–1,400 tokens. The existing small-grid choices stay in place.
`AF3_DISABLE_FOLD_GRID=1` restores the previous dispatch for both.
The selection follows each request, including changes in eligibility
and precision within a resident server.

For a normalized 128-channel row z, the sum of its elements is zero
in real arithmetic. With a = gamma times w and b = beta dot w,
project z + 1/4 onto a + (4b − sum(a))/128. This produces the same
scalar as projecting the original affine LayerNorm output onto w
in real arithmetic. Rounding the transformed weights and intermediate
activations to FP16 changes the numerical result. The bridge still
reduces the updated BF16 residual in the same half-warp order.

The isolated bridge probe used synthetic inputs at 600, 800, 1,000,
1,200 and 1,400 tokens. Folding gave a 1.147× geometric mean against
the original packed bridge. Combining the bias projection with K
in a 136-column FP32-accumulating product gave 0.999× on its own.
Combining it with V gave 0.932×. Both of those matched the pair,
QKV and bias bytes. A separate experiment with a four-lane LayerNorm
reduction plus folding gave 1.165×, changing the reduction order.
The timings below use folding alone.

Paired runs against fbfcea9c used one warm-up per worker and four
timed requests per arm in BAABABBA order. Positive values are ms saved.
At 1,200 the longest control run was 4,923 ms, inflating the wall
difference. Median wall savings there were about 66 ms.

| Tokens | Trunk saved | Wall saved |
|---:|---:|---:|
| 600 | 7.10 | 9.22 |
| 800 | 11.00 | 13.10 |
| 1000 | 37.33 | 44.61 |
| 1200 | 59.42 | 80.37 |

Eight paired seeds per length, five samples per seed. Average the
per-chain pLDDT within each sample, then average the five samples.
Changes are new minus previous. These are confidence metrics on
repeated 5CAJ crops. They do not measure structural accuracy.

| Tokens | Previous pLDDT SD | Δ pLDDT | Δ pTM | Δ ipTM |
|---:|---:|---:|---:|---:|
| 600 | 0.374 | +0.040 | +0.00050 | +0.00075 |
| 1000 | 0.399 | −0.011 | −0.00050 | −0.00075 |
| 1200 | 0.355 | −0.086 | −0.00225 | −0.00075 |
| 1400 | 0.352 | −0.111 | −0.00175 | −0.00100 |

Seed 1 at 1,200 lost 0.824 pLDDT. Disabling the change reproduced
all 57 files at 600, 1,000 and 1,400. Two 800-token mixed-mode
sequences starting in opposite modes reproduced all 19 files
per request. The ATP ligand fallback matched all 123 files.

The separate sweep uses wall time in ms on repeated 5CAJ crops
with four passes, 1,024 MSA rows, 200 steps, five samples and seed 1.
Average calls two and three and compare to default main 28175e1d.
At 600 the sweep lost 6.0 ms in approximate 8-bit despite the paired
gain. At 1,400 the sweep saved 73.2 ms in the same mode.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 431.73 | 482.36 | 415.31 | 481.10 |
| 400 | 1643.77 | 953.40 | 1096.90 | 877.02 | 1075.47 |
| 600 | 3106.51 | 1717.44 | 1956.48 | 1507.48 | 1854.21 |
| 800 | 5164.52 | 2772.31 | 3172.98 | 2374.44 | 2998.86 |
| 1000 | 7938.60 | 4092.65 | 4697.55 | 3373.19 | 4351.83 |
| 1200 | 11492.65 | 5904.71 | 6769.92 | 4799.10 | 6232.23 |
| 1400 | 16152.59 | 8021.46 | 9361.10 | 6351.66 | 8560.26 |
| Geomean | 1.0000× | 1.8341× | 1.6024× | 2.1284× | 1.6920× |

All 437 files outside the five changed OpenBind-0 cases matched
fbfcea9c. The sweep recorded no PV retries. All 532 AF3 files
matched the 9088b383 references. AF3, AF2 and EF2 gates passed.

The four-lane experiment saved another 2.0–11.5 ms of paired
trunk time at 600–1,200. Its separate 8-bit approximate sweep
measured 2.1227×. The two unchanged short cases ran slower
in that sweep, so the difference needs a paired comparison
before attributing it to the kernel.

### Select the 1,200-wide FP8 triangle plan before graph capture

The 114-SM H100 approximate AF3 and OpenBind-0 protein paths
already pad the input pitch to 1,280 for the 1,200-wide product.
On CUDA 12.8 the first four fast accumulation candidates miss
the 176×128 tile. Ask for eight at this width when requesting
tile 201. The existing matcher still requires algorithm 66,
stage ID 36, split count 1 and zero workspace. A miss keeps the
first heuristic result. Default precision, 16-bit paths and
the accumulation mode are unchanged.

Run the paired probe with the new binary to restore tile 423
in the second arm. Use 201 against 4d79267b. Omit `--fp8` for
a BF16-input comparison. Allow enough memory for two workers.

```bash
flock /tmp/cf-lock python3 dev/probes/triangle_pick.py \
  --binary ./cf-af3 --bundle "$HOME/.cache/localfold/af3am-openbind0" \
  --input "$inputs/1200" --fp8 --approx --tile 423
```

The FP8 path uses separate left and right descriptors. Check both
input types, widths, pitches and batch counts and the BF16 destination
before overriding the plan. The helper works on one shape per worker,
uses unsplit library candidates and verifies identical output files
on two warm-ups and eight alternating measured calls.

Using 4d79267b, tile 201 saved 16.94 and 10.17 ms of OpenBind-0
wall time in opposite orders. A third run using the published probe
saved 20.08 ms. AF3 saved 45.26 ms. The same worker experiment with
256 bytes of workspace and unchanged tiles switched the 1,024-wide
FP8 kernel away from static scheduling, with little wall benefit.
At 800, 1,000 and 1,200, extra workspace cost 5.87, 6.98 and
7.40 ms respectively on default 16-bit OpenBind-0. At 1,400
in default 8-bit, replacing tile 29 with tile 20 lost 18.82 ms.

The production binaries ran in order ABBAABABBA, discarding the
first request per binary. At 1,200 tokens in 8-bit approximate mode,
OpenBind-0 wall time fell from 4,748.46 to 4,733.74 ms and AF3
from 9,637.48 to 9,618.99 ms. Trunk savings were 6.35 and 29.95 ms
respectively. All files matched on all 20 requests. Ten OpenBind-0
requests switching modes in both orders also matched. Tracing
confirmed tile 201 with approximation and 29 by default.

#### OpenBind-0

Wall times in ms for repeated 5CAJ crops, four passes, 1,024 MSA
rows, 200 steps, five samples and seed 1. Average calls two and
three against default main 28175e1d. The separate sweep saved only
2.12 ms at 1,200 in approximate 8-bit. Across all seven lengths
that mode fell from 2.1284× to 2.1234×, including variation on
six unchanged shapes. Treat the paired result as a local gain.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 429.79 | 484.35 | 419.34 | 480.32 |
| 400 | 1643.77 | 951.60 | 1096.77 | 879.25 | 1073.43 |
| 600 | 3106.51 | 1714.62 | 1956.50 | 1506.96 | 1853.32 |
| 800 | 5164.52 | 2764.87 | 3170.36 | 2378.73 | 2998.08 |
| 1000 | 7938.60 | 4101.68 | 4708.94 | 3377.44 | 4347.96 |
| 1200 | 11492.65 | 5911.29 | 6782.07 | 4796.97 | 6241.00 |
| 1400 | 16152.59 | 8036.69 | 9382.21 | 6363.26 | 8577.22 |
| Geomean | 1.0000× | 1.8355× | 1.6002× | 2.1234× | 1.6924× |

All 532 files matched 4d79267b, and all 123 ATP fallback files
matched the prior ligand run. AF2, EF2 and AF3 gates passed.

#### AF3

The table uses logged total times. It spans other commits since
9088b383, so only the paired test above isolates the tile change.

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 19 outputs matched 9088b383 in all 28 cases.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 561.30 | 632.50 | 547.00 | 628.20 |
| 400 | 2683.30 | 1449.10 | 1678.00 | 1383.80 | 1657.40 |
| 600 | 5493.60 | 2887.85 | 3336.40 | 2513.05 | 3175.20 |
| 800 | 9790.20 | 5019.50 | 5827.70 | 4237.55 | 5493.00 |
| 1000 | 15623.00 | 7856.50 | 9125.45 | 6410.20 | 8382.35 |
| 1200 | 23465.00 | 11808.45 | 13724.25 | 9537.00 | 12506.05 |
| 1400 | 33648.50 | 16646.35 | 19385.20 | 13066.05 | 17610.30 |
| Geomean | 1.0000× | 1.9084× | 1.6514× | 2.2139× | 1.7490× |
| Change vs 9088b383 | | +0.77% | +0.54% | +1.56% | +0.74% |

### Separate BF16 triangle plans at 800 tokens

On the 114-SM H100 the 800-wide BF16 contraction pads both inputs
to a pitch of 832. NEON X118's tile 29 remains the default. Under
`--approx`, request tile 30, keeping tile 421 as the fallback. The
cache key includes the requested tile, so a resident worker can
switch modes. Both modes use unsplit zero-workspace plans and the
same arithmetic as before. FP8 paths are unchanged.

To compare with 1e72ba50, run this on that checkout and repeat
with `--reverse`. On the new binary use `--tile 421` to restore
the previous plan. The worker keeps weights resident.

```bash
flock /tmp/cf-lock python3 dev/probes/triangle_pick.py \
  --binary ./cf-af3 --bundle "$HOME/.cache/localfold/af3am-openbind0" \
  --input "$inputs/800" --approx --tile 30
```

The same-binary OpenBind-0 probe saved 9.05 and 16.74 ms in two
orders. Replacing the default tile gave mixed results. With separate
production builds, each worker warmed once before eight alternating
requests. The trunk gain repeated, while wall time varied by order.

| Model | Order after warm-up | Old wall ms | New wall ms | Trunk saved ms | Wall saved ms |
|---|---|---:|---:|---:|---:|
| OpenBind-0 | BAABABBA | 2974.81 | 2939.84 | 6.10 | 34.98 |
| OpenBind-0 | ABBABAAB | 2979.35 | 2975.06 | 5.77 | 4.28 |
| AF3 | BAABABBA | 5523.45 | 5520.92 | 0.22 | 2.53 |

Each of the 30 requests reproduced all 19 reference files. Tracing
confirmed tiles 30 and 29. Ten OpenBind-0 requests switching between
modes in both directions also matched, as did 123 ATP fallback files.

#### OpenBind-0

Wall times in ms for repeated 5CAJ crops. Four passes, 1,024 MSA
rows, 200 steps, five samples and seed 1. Average calls two and
three against default main 28175e1d. The table uses the full sweep
after updating the C++ submodule for ESMFold2 sample forwarding.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 428.80 | 515.35 | 423.43 | 476.27 |
| 400 | 1643.77 | 971.59 | 1095.94 | 884.45 | 1073.01 |
| 600 | 3106.51 | 1712.95 | 1955.59 | 1510.82 | 1854.44 |
| 800 | 5164.52 | 2766.48 | 3165.30 | 2373.92 | 2990.89 |
| 1000 | 7938.60 | 4086.90 | 4692.05 | 3412.92 | 4343.88 |
| 1200 | 11492.65 | 5865.39 | 6782.53 | 4779.53 | 6227.87 |
| 1400 | 16152.59 | 8011.76 | 9376.83 | 6353.02 | 8559.46 |
| Geomean | 1.0000× | 1.8346× | 1.5876× | 2.1169× | 1.6963× |

All 532 files matched 1e72ba50. The 800-token approximate 16-bit
case saved 7.19 ms in this sweep. The default 16-bit geometric mean
fell from 1.6002× to 1.5876×. One unchanged 200-token request spent
71.66 ms outside the logged forward time. Seven additional warm calls
averaged 479.22 ms there, compared with 515.35 ms in the sweep.
At 400 in default 8-bit, seven more calls averaged 945.59 ms against
971.59 ms. The table retains the original two-call measurements.

#### AF3

The AF3 sweep used the binary from before the C++ pin refresh.
The only upstream change was forwarding ESMFold2's sample count
and updating its help. Comparing the rebuilt AF3 executable with the
timed binary found identical GPU instructions in all 1,645 text
sections. The rebuilt AF3, AF2 and EF2 gates passed. The paired
measurements above give a better estimate of the tile's contribution
than changes on the other lengths.

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 19 outputs matched 1e72ba50 in all 28 cases.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 568.70 | 617.20 | 563.90 | 626.20 |
| 400 | 2683.30 | 1411.80 | 1663.40 | 1414.40 | 1647.60 |
| 600 | 5493.60 | 2840.55 | 3325.05 | 2518.00 | 3159.85 |
| 800 | 9790.20 | 4973.70 | 5810.20 | 4233.45 | 5471.85 |
| 1000 | 15623.00 | 7825.75 | 9117.10 | 6402.35 | 8375.20 |
| 1200 | 23465.00 | 11786.25 | 13717.85 | 9505.05 | 12492.85 |
| 1400 | 33648.50 | 16599.55 | 19372.85 | 13024.15 | 17596.20 |
| Geomean | 1.0000× | 1.9213× | 1.6613× | 2.1995× | 1.7541× |
| Change vs 1e72ba50 | | +0.68% | +0.60% | -0.65% | +0.29% |

### Share one query tile's bias across five diffusion samples

This adapts the SW128 transfers in NEON X121 (94e4207b). One
warpgroup per sample owns a single query tile with 24 FP32 output
registers per thread. A sixth warpgroup loads the five samples in
one TMA box per operand. Each block needs one copy of the bias
shared by the five consumers. On the 114-SM H100 the 16 heads
need 112 blocks for seven query tiles and 208 for thirteen.

The two slots for each of bias, keys and values have separate
barriers. A consumer releases the bias after the shared load, K
after the last score instruction and V after the final product.
The producer reuses the penultimate key slot for the gate. Scaling
Q takes two threads per row over three iterations. Shared memory
uses a 64-channel stride for the 48-channel transfers. The output
accumulation, exponential and final gate use the same arithmetic
as the six-consumer path.

The two-query variant using FP32 PV spilled 644–692 bytes of loads
and serialized matrix instructions. At 800 it cost 116–126 µs
against 50–56 µs. A single barrier per stage in the one-query
variant also lost at 800. The independent barriers preserved
overlap. The six-consumer schedule was faster at 1,000 tokens and
the usual paired schedule won at 600. Neither changes here.

#### Paired OpenBind-0 measurements

Microseconds per attention call are medians of three batches of
80 launches timed with CUDA events per arm in ABBAAB order. The wall columns
show milliseconds saved over full warm folds using the same build,
with A disabling the new schedule. Each worker warms once. Test
both orders because unrelated stages can move by several ms.

| Tokens | Mode | Old µs | Five µs | BAABABBA ms | ABBABAAB ms | Use five |
|---:|---|---:|---:|---:|---:|---|
| 400 | 8-bit | 16.79 | 14.35 | 10.46 | 9.74 | Yes |
| 400 | 16-bit | 16.69 | 14.46 | 9.19 | 8.92 | Yes |
| 400 | Approx 8-bit | 14.02 | 13.01 | −1.26 | 1.11 | No |
| 400 | Approx 16-bit | 14.19 | 13.10 | 2.89 | 2.30 | Yes |
| 800 | 8-bit | 54.35 | 53.78 | −2.38 | 2.65 | No |
| 800 | 16-bit | 52.86 | 52.04 | −4.22 | −7.63 | No |
| 800 | Approx 8-bit | 52.71 | 50.77 | 10.17 | 12.79 | Yes |
| 800 | Approx 16-bit | 52.92 | 51.79 | 5.56 | 4.93 | Yes |

At 743 TFLOP/s the two 48-channel products for 80 sample-head
pairs take at least 3.70 µs for 448 queries and 400 keys, or
13.76 µs for 832 queries and 800 keys. The selected kernels take
3.54–3.91× and 3.69–3.76× those floors including softmax and gating.
All 160 requests matched all 19 reference files. Select by the
actual exponential and output type, so overrides and fallback
passes follow the arithmetic in use.

`AF3_DISABLE_TOK5=1` restores the previous schedule. The probe
compares every output byte for every length from 385 to 448 and
769 to 832 in all four modes. The separate six-group and paired
checks disable the new schedule so they still exercise their own
controls. All 16 new kernel variants compiled without spills at
80 registers per thread. All 16 GPU text sections matched between
the split build and the full build.

```bash
bash dev/probes/tok112.sh --five
bash dev/probes/tok112.sh --six
bash dev/probes/tok112.sh --paired
```

#### Production comparisons against cad3bf85

Two separate binaries, one warm request per worker, then BAABABBA
with the prior binary as A. All 19 files matched for each of the
70 requests. Positive values are savings in ms.

| Model | Tokens | Mode | Old wall | New wall | Diffusion saved | Wall saved |
|---|---:|---|---:|---:|---:|---:|
| OpenBind-0 | 400 | 8-bit | 921.03 | 910.24 | 11.20 | 10.79 |
| OpenBind-0 | 400 | 16-bit | 1095.02 | 1083.98 | 11.93 | 11.04 |
| OpenBind-0 | 400 | Approx 16-bit | 1064.94 | 1063.49 | 2.65 | 1.46 |
| OpenBind-0 | 800 | Approx 8-bit | 2361.64 | 2344.23 | 14.42 | 17.41 |
| OpenBind-0 | 800 | Approx 16-bit | 2980.12 | 2976.14 | 9.35 | 3.98 |
| AF3 | 400 | 8-bit | 1466.13 | 1456.83 | 10.12 | 9.30 |
| AF3 | 800 | Approx 8-bit | 4285.31 | 4274.98 | 9.45 | 10.33 |

#### OpenBind-0

Wall times in ms for repeated 5CAJ crops. Four passes, 1,024 MSA
rows, 200 steps, five samples and seed 1. Average calls two and
three against default main 28175e1d. The separate sweep includes
run-to-run variation at unchanged lengths.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 427.50 | 485.55 | 422.33 | 487.39 |
| 400 | 1643.77 | 932.36 | 1088.32 | 885.50 | 1070.55 |
| 600 | 3106.51 | 1708.12 | 1953.60 | 1508.94 | 1853.29 |
| 800 | 5164.52 | 2762.01 | 3166.08 | 2361.13 | 2978.04 |
| 1000 | 7938.60 | 4099.17 | 4697.86 | 3379.70 | 4345.47 |
| 1200 | 11492.65 | 5881.97 | 6776.66 | 4780.38 | 6230.14 |
| 1400 | 16152.59 | 8049.52 | 9380.86 | 6357.82 | 8559.93 |
| Geomean | 1.0000× | 1.8446× | 1.6028× | 2.1221× | 1.6922× |

All 532 files matched cad3bf85. The five selected cases each saved
time in the sweep. Approximate 16-bit nevertheless fell from 1.6963×
to 1.6922×. The unchanged 200-token case alone took 11.12 ms longer.
The ATP fallback matched all 123 files. AF3, AF2 and EF2 gates passed.

#### AF3

At 400 in default 8-bit, the separate sweep took 24.80 ms longer
despite the paired 9.30 ms saving. At 800 in approximate 8-bit both
comparisons saved about 10 ms.

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 19 outputs matched cad3bf85 in all 28 cases.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 560.40 | 630.00 | 555.00 | 619.10 |
| 400 | 2683.30 | 1436.60 | 1669.30 | 1400.40 | 1635.10 |
| 600 | 5493.60 | 2882.30 | 3333.45 | 2516.75 | 3148.80 |
| 800 | 9790.20 | 5011.70 | 5820.80 | 4222.70 | 5463.80 |
| 1000 | 15623.00 | 7851.65 | 9113.65 | 6403.50 | 8392.90 |
| 1200 | 23465.00 | 11786.00 | 13706.90 | 9503.55 | 12510.70 |
| 1400 | 33648.50 | 16621.20 | 19353.50 | 13037.20 | 17610.85 |
| Geomean | 1.0000× | 1.9132× | 1.6551× | 2.2083× | 1.7591× |
| Change vs cad3bf85 | | -0.42% | -0.37% | +0.40% | +0.28% |

### Fuse the OpenBind-0 single conditioning projections and gates

NEON X122 and WARP C149 used half inputs for the two transitions.
Here each 8,192-row chunk stays together through both transitions
and the embedding projection. The existing Hopper SwiGLU kernel
writes the gated half tensor directly. This uses 18 MiB of temporary
storage and 2.25 MiB of packed weights. Normalization reductions
and residual updates stay in FP32. Every diffusion level is evaluated.
The embedding norm can omit the offset.

The half rounding changes predictions. Only the five-sample
OpenBind-0 protein path on the 114-SM Hopper with `--approx` and
at least 12,288 conditioning rows uses this code.
`AF3_DISABLE_PRE_SINGLE=1` restores the previous path.

At 8,192 rows, the fused projection and gate took 26.3 µs against
85.1 µs for a separate cuBLAS projection with half inputs, FP32
intermediate and gate. The half outputs matched in the synthetic
test. At 743 TFLOP/s the projection floor is 13.0 µs (2.02×).
Full chunks in the 1,400-token trace averaged 26.7 µs. The down
and embedding projections took 23.7–24.6 µs against a 6.5 µs
compute floor (3.6–3.8×). Normalization took 11.6–19.7 µs for
18 MiB per chunk, 1.2–2.0× a 1,949 GB/s streaming estimate.
Cache reuse affects that comparison.

Warm GPU spans from the end of base addition through embedding
projection in approximate 8-bit, including launch gaps, fell from
2.17 to 0.82 ms at 200 tokens, 7.34 to 4.05 ms at 800 and 12.25
to 6.33 ms at 1,400. More launches limit the gain at long lengths.

#### Paired OpenBind-0 wall times

Two resident workers with the same binary, one warmup each,
then BAABABBA with B using the new code. Means of four calls
per worker in ms. The controls matched baff8f13. Unrelated
stage variation contributes to the wall differences.

| Tokens | Approx bits | Control | Fused | Diffusion saved | Wall saved |
|---:|---:|---:|---:|---:|---:|
| 200 | 8 | 405.95 | 405.37 | 3.02 | 0.58 |
| 400 | 16 | 1070.94 | 1069.78 | 2.25 | 1.17 |
| 600 | 16 | 1807.53 | 1806.16 | 2.65 | 1.38 |
| 800 | 8 | 2363.64 | 2359.19 | 5.12 | 4.44 |
| 1000 | 8 | 3358.49 | 3354.34 | 4.47 | 4.15 |
| 1400 | 16 | 8561.18 | 8547.53 | 8.28 | 13.65 |

#### OpenBind-0 confidence checks

Seeds 1–8, five samples each. Changes from baff8f13 in mean
chain pLDDT, pTM and ipTM. These are confidence metrics on
two crops. They do not measure structural accuracy directly.

| Tokens | Approx bits | Prior pLDDT SD | Δ pLDDT | Δ pTM | Δ ipTM |
|---:|---:|---:|---:|---:|---:|
| 600 | 8 | 0.262 | +0.054 | +0.00150 | +0.0035 |
| 1200 | 8 | 0.525 | −0.077 | 0 | −0.0010 |
| 600 | 16 | 0.320 | +0.030 | 0 | 0 |
| 1200 | 16 | 0.425 | +0.013 | −0.00025 | −0.0010 |

The largest single-seed drop was 0.216 pLDDT. The ATP fallback
matched all 123 files across eight seeds and 40 samples with
mean ligand bond RMS error 0.0534 Å.

#### OpenBind-0 sweep

H100 PCIe 350 W, CUDA 12.8. Resident wall times in ms for repeated
5CAJ crops. Three recycles (four passes), 1,024 MSA rows, 200
steps, five samples and seed 1. Average calls two and three
against default main 28175e1d.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 431.34 | 484.18 | 417.17 | 478.07 |
| 400 | 1643.77 | 938.32 | 1090.80 | 881.60 | 1069.80 |
| 600 | 3106.51 | 1711.85 | 1955.39 | 1505.68 | 1850.86 |
| 800 | 5164.52 | 2764.69 | 3170.52 | 2372.77 | 2972.91 |
| 1000 | 7938.60 | 4097.40 | 4699.91 | 3378.70 | 4339.34 |
| 1200 | 11492.65 | 5878.19 | 6782.70 | 4785.35 | 6225.67 |
| 1400 | 16152.59 | 8038.70 | 9387.70 | 6364.90 | 8557.15 |
| Geomean | 1.0000× | 1.8404× | 1.6019× | 2.1257× | 1.6984× |

Relative to baff8f13 the approximate sweep improved 0.17% in
8-bit and 0.37% in 16-bit. Default 8-bit and 16-bit measured
0.23% and 0.06% slower on unchanged paths. All 266 default
files matched. Switching between default and approximate 16-bit
at 200 and 800 tokens matched all 190 files from independent
workers. AF3, AF2 and EF2 gates passed.

#### AF3 control sweep

The new dispatch excludes AF3. All 532 files matched.

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 19 outputs matched baff8f13 in all 28 cases.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 567.60 | 631.00 | 553.80 | 619.50 |
| 400 | 2683.30 | 1436.30 | 1671.90 | 1401.70 | 1640.80 |
| 600 | 5493.60 | 2883.65 | 3337.10 | 2521.15 | 3171.35 |
| 800 | 9790.20 | 5013.70 | 5828.60 | 4225.75 | 5491.10 |
| 1000 | 15623.00 | 7860.15 | 9122.95 | 6403.30 | 8398.45 |
| 1200 | 23465.00 | 11791.80 | 13713.40 | 9517.70 | 12521.25 |
| 1400 | 33648.50 | 16613.80 | 19374.45 | 13058.75 | 17606.45 |
| Geomean | 1.0000× | 1.9092× | 1.6532× | 2.2069× | 1.7547× |
| Change vs baff8f13 | | -0.21% | -0.12% | -0.06% | -0.25% |

### Share token attention across five samples and two queries

This revisits NEON X121 (94e4207b). Four warpgroups each reuse
a bias tile across two samples. The fifth handles the last sample
at both queries. Three shared slots alternate K and V. Ten query
tiles at 600 tokens need 80 blocks, thirteen at 800 need 112.
Both fit one wave on the 114-SM H100 PCIe. The odd last tile
duplicates the query for barrier participation and omits its store.

Two FP32 output tiles used 48 registers per thread and spilled
644–692 bytes of loads. Half accumulation fits both in 24 registers.
The new kernels compiled without spills at 80 registers per thread,
with 40 for the producer and 88 per consumer after redistribution.
Softmax sums and the final gate remain FP32. We update the peak
when the score exceeds it by two in log2 units. Shifting the
packed exponential scale down by seven powers of two to 29/128
leaves headroom in the half numerator. This changes rounding.

Only five-sample, 16-head OpenBind-0 protein jobs with `--approx`
on this card use it, at 593–608 or 785–800 tokens. These have
a 32-key tail. The initial wider probe lost at 400, 1,000, 1,200
and 1,400. Retain the previous paths there. To reproduce the
control, set `AF3_DISABLE_TOK_DUAL=1`.

#### Kernel measurements

CUDA event times in µs, median of three batches of 80 launches per
arm in ABBAAB order. The compute floor counts the padded score and
value products at 743 TFLOP/s, including the duplicate at 800.

| Tokens | Approx bits | Previous | Dual | Compute floor | Dual / floor |
|---:|---:|---:|---:|---:|---:|
| 600 | 8 | 30.03 | 25.92 | 8.04 | 3.22× |
| 600 | 16 | 30.95 | 27.08 | 8.04 | 3.37× |
| 800 | 8 | 44.83 | 40.64 | 14.82 | 2.74× |
| 800 | 16 | 46.10 | 42.57 | 14.82 | 2.87× |

`bash dev/probes/tok112.sh --dual` tests all 32 eligible lengths
and the four adjacent lengths in four modes. The largest relative
RMS difference on synthetic data was 0.00403 in approximate 16-bit
and 0.011243 in approximate 8-bit. Repeating with different output
sentinels produced identical bytes. All control paths matched.

#### Paired full predictions

Resident workers with the same binary and one warmup each. A
disables the schedule. Average four calls each in BAABABBA order.
The split build repeated the test in reverse case order. Times in
ms, including the variation in unrelated stages.

| Tokens | Approx bits | Control wall | Dual wall | Diffusion saved | Wall saved | Split wall saved |
|---:|---:|---:|---:|---:|---:|---:|
| 600 | 8 | 1475.22 | 1472.90 | 13.60 | 2.32 | 21.57 |
| 600 | 16 | 1846.96 | 1842.41 | 1.75 | 4.54 | 4.61 |
| 800 | 8 | 2357.28 | 2328.50 | 30.83 | 28.77 | 24.15 |
| 800 | 16 | 2931.24 | 2902.46 | 32.38 | 28.78 | 22.73 |

The biggest production wall saving was at 800. At 600 in 8-bit
the trunk took 10.92 ms longer in the production comparison.
The separate split run shows why a single wall timing is noisy.

A separate ten-recycle check used eleven passes, the same seed 1,
five samples, 200 steps and the same paired order in production.
These times compare against the disabled path at ten recycles.

| Tokens | Approx bits | Control wall | Dual wall | Wall saved | Δ pLDDT |
|---:|---:|---:|---:|---:|---:|
| 600 | 8 | 2494.35 | 2484.65 | 9.71 | −0.016 |
| 600 | 16 | 3186.71 | 3180.14 | 6.58 | −0.272 |
| 800 | 8 | 4198.95 | 4177.30 | 21.65 | −0.066 |
| 800 | 16 | 5476.01 | 5457.48 | 18.53 | +0.020 |

#### Three-recycle confidence and fallback checks

Seeds 1–8, five samples per seed, against 736eac87. Average the
per-chain pLDDT first. The largest single-seed drop was 0.255.
These confidence checks on two crops do not establish accuracy
on other structures.

| Tokens | Approx bits | Prior pLDDT SD | Δ pLDDT | Δ pTM | Δ ipTM |
|---:|---:|---:|---:|---:|---:|
| 600 | 8 | 0.271 | −0.012 | +0.00025 | +0.00175 |
| 600 | 16 | 0.324 | −0.027 | +0.00050 | +0.00100 |
| 800 | 8 | 0.382 | +0.027 | 0 | +0.00075 |
| 800 | 16 | 0.278 | −0.006 | −0.00025 | −0.00100 |

ATP falls back to the original path. All 123 files matched over
eight seeds, with mean ligand bond RMS error 0.0534 Å across 40
samples. AF2, EF2 and AF3 gates passed.

#### OpenBind-0 sweep

H100 PCIe 350 W, CUDA 12.8. Resident wall times in ms for repeated
5CAJ crops. Three recycles (four passes), 1,024 MSA rows, 200
steps, five samples and seed 1. Average calls two and three
against default main 28175e1d.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 428.38 | 483.22 | 417.01 | 480.86 |
| 400 | 1643.77 | 937.99 | 1090.36 | 878.94 | 1070.25 |
| 600 | 3106.51 | 1715.55 | 1954.77 | 1500.36 | 1849.68 |
| 800 | 5164.52 | 2766.03 | 3163.76 | 2331.30 | 2939.21 |
| 1000 | 7938.60 | 4094.00 | 4704.30 | 3375.53 | 4331.46 |
| 1200 | 11492.65 | 5906.95 | 6778.02 | 4767.77 | 6089.25 |
| 1400 | 16152.59 | 8022.12 | 9378.91 | 6387.25 | 8514.81 |
| Geomean | 1.0000× | 1.8411× | 1.6032× | 2.1336× | 1.7069× |

Relative to 736eac87 the approximate geomeans improved by 0.37%
and 0.50%. The default paths measured 0.04% and 0.08% faster.
Run-to-run variation contributes to all four changes. The clearest
paired gains were at 800. All 456 files outside the four affected
cases matched. A 16-bit worker switching default and approximate
modes across both sizes matched 190 files from independent workers.
The split build matched all 76 affected files and took 7.19 seconds
to rebuild six token shards and link with cached objects.

#### AF3 control sweep

This dispatch excludes AF3. All 532 files matched. Changes here
measure timing variation.

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 19 outputs matched 736eac87 in all 28 cases.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 559.50 | 629.80 | 555.90 | 624.30 |
| 400 | 2683.30 | 1432.70 | 1672.80 | 1401.90 | 1637.90 |
| 600 | 5493.60 | 2883.15 | 3335.55 | 2517.75 | 3159.20 |
| 800 | 9790.20 | 5023.95 | 5823.00 | 4217.85 | 5458.25 |
| 1000 | 15623.00 | 7854.65 | 9112.10 | 6393.90 | 8370.85 |
| 1200 | 23465.00 | 11796.30 | 13713.05 | 9504.85 | 12471.10 |
| 1400 | 33648.50 | 16601.80 | 19358.65 | 12971.40 | 17592.60 |
| Geomean | 1.0000× | 1.9136× | 1.6543× | 2.2097× | 1.7577× |
| Change vs 736eac87 | | +0.23% | +0.07% | +0.13% | +0.17% |

### Share the two-query token kernel between AF3 and OpenBind-0

The half accumulator schedule from f282a20e now handles 10–14
query tiles on both models. It requires the five-sample, 16-head
Hopper path, 114 SMs and approximate protein attention. There are
four final key widths, rounded up to 16, 32, 48 or 64. Use
`AF3_DISABLE_TOK_DUAL=1` for the previous AF3 schedule. OpenBind-0
already used the dual kernel at 593–608 and 785–800.

In the 16-token increment sweep the dual kernel lost at 464–512.
At nine query tiles the result depended on the tail and precision.
All 20 sizes from 592 through 896 were faster in both precisions.
The table shows representative CUDA event medians in µs over three
batches per arm, 50 launches per batch, ABBAAB order. The 743
TFLOP/s compute floor counts the padded score and value products
including a duplicated query for odd query counts.

| Tokens | Control 8 | Dual 8 | Control 16 | Dual 16 | Floor | Dual / floor (8, 16) |
|---:|---:|---:|---:|---:|---:|---:|
| 592 | 27.85 | 25.64 | 29.31 | 26.80 | 7.83 | 3.27×, 3.42× |
| 672 | 38.07 | 31.51 | 39.30 | 33.90 | 10.67 | 2.95×, 3.18× |
| 768 | 44.42 | 40.31 | 45.42 | 41.67 | 12.19 | 3.31×, 3.42× |
| 800 | 46.25 | 41.99 | 47.32 | 43.46 | 14.82 | 2.83×, 2.93× |
| 896 | 54.06 | 47.76 | 55.66 | 49.06 | 16.60 | 2.88×, 2.96× |

CUPTI confirmed the launch dimensions in a separate probe. Each
dual block has 768 threads. The one-sample, two-query control
(1s2q) has 384 threads per block with a grid of 5 × ceil(QT/2) × 16,
where QT counts 64-token query tiles. The five-sample, one-query
control (5s1q) has 768 threads per block with a 13 × 16 × 1 grid.
Dual uses a one-dimensional grid of 16 × ceil(QT/2) blocks.

#### Paired full predictions

Controls and candidates ran as resident workers of the same
executable. After one warmup each, production ran ABBABAAB for
AF3 and ABBA for OpenBind-0. The split build ran BAABABBA and
BAAB respectively. B enables the dual kernel. All rows use
`--approx`, 1,024 MSA rows, 200 steps and five samples.
AF3 uses ten recycles, seed 0 and the built-in total. OpenBind-0
uses three recycles, seed 1 and wall time on additional 5CAJ crops.
Positive numbers are milliseconds saved. Noise in other stages
affects the totals, especially at 672, 768 and 848.

| Model | Tokens | Bits | QT | Control | Dual blocks | Diffusion | Production | Split |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| AF3 | 600 | 8 | 10 | 1s2q | 80 | 7.83 | 7.50 | 5.30 |
| AF3 | 600 | 16 | 10 | 1s2q | 80 | 4.70 | 3.75 | 6.40 |
| AF3 | 800 | 8 | 13 | 5s1q | 112 | 28.55 | 26.25 | 27.55 |
| AF3 | 800 | 16 | 13 | 5s1q | 112 | 30.70 | 22.95 | 23.83 |
| OB0 | 588 | 8 | 10 | 1s2q | 80 | 12.30 | 11.21 | 10.33 |
| OB0 | 640 | 16 | 10 | 1s2q | 80 | 5.30 | 2.57 | 7.68 |
| OB0 | 672 | 8 | 11 | 1s2q | 96 | 30.50 | 32.03 | 53.43 |
| OB0 | 688 | 16 | 11 | 1s2q | 96 | 24.75 | 26.81 | 25.79 |
| OB0 | 768 | 8 | 12 | 1s2q | 96 | 32.00 | 30.14 | 63.60 |
| OB0 | 832 | 16 | 13 | 5s1q | 112 | 32.55 | 34.31 | 28.87 |
| OB0 | 848 | 8 | 14 | 1s2q | 112 | 42.55 | 42.42 | 6.12 |
| OB0 | 896 | 16 | 14 | 1s2q | 112 | 20.65 | 26.68 | 21.90 |

#### Confidence and fallback checks

AF3 mean changes against f282a20e across seeds 1–8 and five
samples each. The largest single-seed drop was 0.197 pLDDT.
Split and production runs agreed on the three measured scores
for all 32 seed, precision and length combinations. Two crops
test confidence variation and cannot establish general accuracy.

| Tokens | Approx bits | Prior chain pLDDT SD | Δ pLDDT | Δ pTM | Δ ipTM |
|---:|---:|---:|---:|---:|---:|
| 600 | 8 | 0.378 | +0.017 | +0.00125 | +0.00075 |
| 600 | 16 | 0.434 | −0.003 | 0 | +0.00075 |
| 800 | 8 | 0.794 | −0.051 | +0.00050 | −0.00050 |
| 800 | 16 | 0.677 | −0.0004 | +0.00050 | 0 |

`bash dev/probes/tok112.sh --dual` covered 576–897 tokens in
all four modes. Worst relative RMS errors were 0.004079 in
approximate 16-bit and 0.011635 in approximate 8-bit. The control
cases matched exactly. Repeats with different sentinels agreed.
ATP at 692 tokens matched all 123 files per model over eight seeds.
Mean ligand bond RMS error across 40 samples was 0.0496 Å in AF3
and 0.0534 Å in OpenBind-0.

#### AF3 sweep

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 19 outputs matched f282a20e outside the four affected cases.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 562.10 | 629.80 | 549.60 | 620.30 |
| 400 | 2683.30 | 1437.10 | 1672.40 | 1391.80 | 1643.40 |
| 600 | 5493.60 | 2882.55 | 3342.55 | 2499.60 | 3154.35 |
| 800 | 9790.20 | 5019.00 | 5827.50 | 4191.35 | 5438.50 |
| 1000 | 15623.00 | 7768.20 | 9134.70 | 6397.65 | 8375.85 |
| 1200 | 23465.00 | 11766.85 | 13730.00 | 9499.10 | 12516.20 |
| 1400 | 33648.50 | 16595.20 | 19382.95 | 13058.30 | 17533.85 |
| Geomean | 1.0000× | 1.9157× | 1.6525× | 2.2178× | 1.7595× |
| Change vs f282a20e | | +0.11% | -0.11% | +0.37% | +0.11% |

The four affected AF3 cases all improved. A 16-bit resident worker
alternating modes matched all 190 files from independent workers.
The small timing changes on default paths include run-to-run noise.

#### OpenBind-0 control sweep

Resident wall times in ms for three recycles, seed 1. Average calls
two and three on the seven standard 5CAJ crops. The previous kernel
selection was already the same on these inputs. All 532 files matched.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 430.45 | 485.47 | 415.89 | 473.73 |
| 400 | 1643.77 | 940.44 | 1090.56 | 879.75 | 1064.22 |
| 600 | 3106.51 | 1713.37 | 1953.86 | 1498.70 | 1844.24 |
| 800 | 5164.52 | 2769.58 | 3173.78 | 2343.94 | 2956.25 |
| 1000 | 7938.60 | 4072.19 | 4705.78 | 3373.38 | 4333.94 |
| 1200 | 11492.65 | 5865.36 | 6784.01 | 4784.62 | 6217.16 |
| 1400 | 16152.59 | 8039.35 | 9394.99 | 6346.75 | 8553.52 |
| Geomean | 1.0000× | 1.8418× | 1.6008× | 2.1338× | 1.7049× |

The measured builds used cpp c2f035d. During testing cpp main
advanced to 73b5ad9. Rebuilt all three models with the new pin
and reran the AF2, EF2 and AF3 gates successfully. All 1,670
CUDA text sections in cf-af3 matched the timed build. Replaying
all 56 cases with the new executable matched 1,064 output files.

### OpenBind-0 transposed values for three-query attention

NEON X123 (a1762084) computes the value product and the softmax
denominator in a single FP8 WGMMA. ASTRA's 144-row mixed projection
now writes that layout directly. Q/K stay FP16 and the gate keeps
its normal layout. Each group of eight rows writes two bytes per
lane to each of two channel stripes. A CTA crossing a sample
boundary switches to the next sample's padded key tile.

On the H100 PCIe, enable this for 8-bit OpenBind-0 protein runs
with `--approx`, five samples and 16 heads. The 35- and 42-tile
projection grids with eight-row alignment cover the eight lengths
below. Block zero keeps its old writer. Set `AF3_DISABLE_TOK_VT=1`
to recover the previous schedule. All samples, recycles, diffusion
steps and transformer blocks still run.

The consumer uses five warpgroups for the five samples. At 16
or 19 query tiles per head it assigns two pairs and four or five
triples, respectively. All 96 or 112 blocks fit in one wave.
At 1,400 tokens, 128 blocks need a second wave. In a synthetic
consumer test that cost 125 µs vs 111 µs, so keep the old path.
At 1,000 and 1,200 tokens the synthetic consumer took about 55
and 66 µs vs 62 and 88 µs with prepacked V. Compute floors are
17.42 and 24.61 µs, counting 16-wide FP16 QK steps and 32-wide
E4M3 PV steps with 56 output columns. The projection floors are
24.55 and 29.46 µs, counting padded 144-row tiles. These use
743 TFLOP/s for half and 1,391 TFLOP/s for FP8.

#### Reuse and padding

Each warp writes the output into its own warpgroup's Q stripe.
The original contiguous output layout overlapped Q stripes of
other warpgroups that could still be reading. WARP independently
checked the overlap. Separately, caching a buffer address alone
allowed stale padding after the scratch pool recycled an address.
A zero probability multiplied by an E4M3 NaN still yields NaN.
Poisoning only the padded values in a 1,200-token test contaminated
all 4,608,000 output bytes. Initialize the buffer again whenever
its address, token count or scratch generation changes. Twelve
consecutive split-build runs then matched all 19 files per run.

The projection probe compares Q, K and gate to cuBLAS and
independently decodes every packed V byte. It checks untouched
padding, the unused old V columns and guard bytes. Use the same
SM architecture and rolling set of 24 buffers as the other
projection probes.

```bash
nvcc -arch=sm_90a -O2 --use_fast_math -std=c++17 -DPROBE_MIX144 -DPROBE_QKV144 \
  dev/probes/dgemm90.cu -lcuda -lcublas -o /tmp/probe-vt
for n in 984 992 1000 1008 1184 1192 1200 1208; do
  PROBE_VT_TOKENS=$n /tmp/probe-vt $(( (5*n+15)/16*16 )) 3072 768
done
```

#### Paired warm wall times

Two workers ran the same production binary, A with the opt-out
and B with transposed V. After one warmup each, order was
BAABABBA for 1,000 and 1,200 and BAAB for the other six lengths.
Times in ms use seed 1, three recycles, 200 steps, five samples,
and 1,024 MSA rows on 5CAJ crops. The last column uses mean
sample pLDDT from the log.

| Tokens | A | B | Wall saved | Diffusion saved | Δ pLDDT |
|---:|---:|---:|---:|---:|---:|
| 984 | 3344.58 | 3309.98 | 34.59 | 36.80 | -0.150 |
| 992 | 3360.43 | 3319.80 | 40.63 | 37.75 | -0.100 |
| 1000 | 3374.07 | 3338.07 | 36.00 | 39.00 | -0.124 |
| 1008 | 3375.52 | 3339.67 | 35.85 | 39.25 | -0.040 |
| 1184 | 4769.42 | 4650.09 | 119.34 | 125.30 | +0.310 |
| 1192 | 4759.65 | 4640.40 | 119.26 | 120.95 | +0.098 |
| 1200 | 4781.25 | 4662.66 | 118.59 | 120.12 | +0.134 |
| 1208 | 4843.84 | 4717.20 | 126.64 | 124.35 | +0.340 |

Mean paired differences in summary confidence over seeds 1–8,
five samples per seed, relative to 3c66da46. The largest single
seed decrease in mean chain pLDDT was 0.2252. These two crops
measure variation on the tested inputs only.

| Tokens | Prior chain pLDDT SD | Δ chain pLDDT | Δ pTM | Δ ipTM |
|---:|---:|---:|---:|---:|
| 1000 | 0.394 | −0.067 | 0.0000 | +0.0005 |
| 1200 | 0.504 | +0.041 | +0.0020 | +0.0020 |

The projection probe passed all eight lengths. At 1,000 tokens
it took 43.50 µs vs 43.87 µs for the original mixed projection.
At 1,200 it took 53.30 vs 52.01 µs. The attention savings above
cover the extra write cost at 1,200. Broadcasting the warpgroup
index at entry reduced R2UR from 168 to 106 on the VT producer,
but the rotating-buffer timing change was within run variation.

#### OpenBind-0 seven-length sweep

H100 PCIe 350 W, CUDA 12.8. Resident wall time in ms, averaging
calls two and three for seed 1 with three recycles and five samples.
The approximate 8-bit geomean improved 0.50% against 3c66da46.
Default 8-bit measured 0.43% slower in this sweep. All 494 files
outside the two affected cases matched. Ten alternating requests
across modes and lengths matched their respective references.
The production worker also matched 19 files across 12 successive
1,200-token approximate requests. AF2, EF2 and AF3 gates passed.
All 123 files from the ligand control matched.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 429.39 | 483.15 | 418.54 | 476.53 |
| 400 | 1643.77 | 961.39 | 1090.90 | 877.50 | 1066.74 |
| 600 | 3106.51 | 1714.90 | 1954.88 | 1491.24 | 1854.04 |
| 800 | 5164.52 | 2767.56 | 3169.59 | 2333.92 | 2942.18 |
| 1000 | 7938.60 | 4099.05 | 4711.55 | 3347.70 | 4348.81 |
| 1200 | 11492.65 | 5884.18 | 6785.08 | 4665.29 | 6224.24 |
| 1400 | 16152.59 | 8046.92 | 9389.28 | 6370.07 | 8564.79 |
| Geomean | 1.0000× | 1.8338× | 1.6018× | 2.1444× | 1.7013× |

#### AF3 control sweep

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 19 outputs matched 3c66da46.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 559.60 | 630.30 | 551.20 | 622.20 |
| 400 | 2683.30 | 1436.80 | 1671.50 | 1398.60 | 1637.00 |
| 600 | 5493.60 | 2882.30 | 3335.90 | 2512.30 | 3137.60 |
| 800 | 9790.20 | 5018.85 | 5827.45 | 4200.15 | 5433.25 |
| 1000 | 15623.00 | 7856.70 | 9137.65 | 6413.50 | 8395.10 |
| 1200 | 23465.00 | 11798.75 | 13724.10 | 9514.95 | 12516.50 |
| 1400 | 33648.50 | 16629.80 | 19374.75 | 13057.90 | 17601.10 |
| Geomean | 1.0000× | 1.9126× | 1.6530× | 2.2118× | 1.7598× |
| Change vs 3c66da46 | | -0.16% | +0.03% | -0.27% | +0.01% |

### OpenBind-0 transposed values across more query lengths

The mixed 144-row projection already produces the transposed value
tiles used by the X123 adaptation above. Extend the consumer to the
other measured row counts on the 114-SM H100. This changes only
eligible protein requests with five samples and 8-bit `--approx`.
Set `AF3_DISABLE_TOK_VT=1` to compare against the original attention.

* At 14 row tiles, each of five consumer warpgroups handles one
  sample and one 64-row query. At 21 or 28 tiles, it handles two
  queries and issues both QK products before the first wait. The
  two PV products also overlap. With 13 query tiles the duplicate
  final query in the last pair never writes output.
* Keep three queries per sample at 35 and 42 row tiles. At 49,
  use the six-consumer schedule with four pipeline stages. Each
  head uses 19 blocks to cover 22 query tiles across five samples.
  The work table groups either three samples with two queries or
  two samples with three queries. Each 3,584-byte value slab
  holds 512 bytes of constants for normalization and 3,072 bytes
  of transposed values. The front 36,864 bytes are reused for
  gates once the earlier consumers have finished.
* NEON's two-query layout and our one-sample-per-warpgroup version
  took 35.38 and 35.35 µs at 800 in the prototype. Keeping the
  latter lets all three query counts share the same kernel.

Isolated CUDA timings in µs. Attention uses prepacked values.
The projection timings include the extra store. Compute lower
bounds use the padded tile counts and 743 TFLOP/s for half and
1,391 TFLOP/s for FP8 on this card. They omit softmax, gates,
synchronization and memory traffic.

| Tokens | Attention prior | Attention VT | Floor | VT / floor | Projection prior | Projection VT | Floor | VT / floor |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 400 | 14.95 | 13.03 | 3.05 | 4.27× | 16.73 | 16.65 | 9.82 | 1.70× |
| 600 | 25.80 | 23.16 | 6.53 | 3.55× | 26.71 | 26.39 | 14.73 | 1.79× |
| 800 | 41.78 | 35.95 | 12.03 | 2.99× | 32.48 | 34.36 | 19.64 | 1.75× |
| 1400 | 114.12 | 93.88 | 33.26 | 2.82× | 59.88 | 60.31 | 34.37 | 1.75× |

#### Paired production measurements

Two resident workers run the same binary with VT disabled on the
control worker. After warming both, alternate four requests per arm
on the seven-length grid and two per arm elsewhere. Timings are
means in ms. The final column measures the change in mean chain
pLDDT over the five samples of seed 1.

| Tokens | Control | VT | Wall saved | Diffusion saved | Δ pLDDT |
|---:|---:|---:|---:|---:|---:|
| 384 | 874.44 | 848.47 | 25.97 | 20.65 | +0.050 |
| 392 | 912.55 | 881.69 | 30.86 | 4.95 | -0.036 |
| 400 | 888.09 | 879.06 | 9.03 | 9.02 | -0.130 |
| 584 | 1508.64 | 1463.81 | 44.83 | 44.30 | -0.516 |
| 592 | 1493.65 | 1480.36 | 13.29 | 11.80 | -0.102 |
| 600 | 1500.17 | 1483.20 | 16.97 | 15.17 | -0.206 |
| 784 | 2291.24 | 2272.84 | 18.40 | 15.90 | -0.272 |
| 792 | 2324.11 | 2310.66 | 13.46 | 17.90 | +0.140 |
| 800 | 2334.93 | 2316.07 | 18.86 | 16.12 | -0.028 |
| 1384 | 6564.64 | 6480.05 | 84.59 | 90.15 | +0.008 |
| 1392 | 6623.75 | 6528.60 | 95.15 | 91.25 | -0.276 |
| 1400 | 6332.97 | 6239.34 | 93.63 | 100.33 | -0.126 |

The two-call tests at 392 and 584 included unusually slow control
calls. Repeating with four warm calls per arm gave 7.66 and 14.94 ms
wall savings respectively, including 7.35 and 13.65 ms in diffusion.
Use the repeats for estimates at those lengths.

Eight paired seeds with five samples each, relative to cae29055.
The additional 584-token input had the largest single-seed loss
in this set (0.517). Its baseline also varied most across seeds.
All five mean pLDDT changes were negative. These confidence
measurements alone cannot establish structural accuracy.

| Tokens | Prior chain pLDDT SD | Δ chain pLDDT | Δ pTM | Δ ipTM |
|---:|---:|---:|---:|---:|
| 400 | 0.288 | −0.048 | −0.00150 | −0.00375 |
| 584 | 1.280 | −0.132 | −0.00225 | −0.00300 |
| 600 | 0.270 | −0.033 | −0.00025 | −0.00225 |
| 800 | 0.376 | −0.034 | −0.00025 | 0.00000 |
| 1400 | 0.361 | −0.073 | +0.00025 | −0.00050 |

#### OpenBind-0 seven-length sweep

H100 PCIe 350 W, CUDA 12.8. Resident wall time in ms, averaging
calls two and three for seed 1 with three recycles, 200 diffusion
steps and five samples. Main is 28175e1d. The 8-bit approximate
geomean improved 0.49% relative to cae29055. All 456 files from
the other 24 cases matched. Ten requests alternating modes and
lengths matched the corresponding reference outputs. Twelve
successive 1,400-token approximate calls also agreed on all 19
files. AF2, EF2 and AF3 gates passed. The ATP control matched all
123 files across eight seeds and 40 samples with mean ligand bond
RMSD 0.0534 Å.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 429.56 | 484.33 | 415.81 | 477.90 |
| 400 | 1643.77 | 941.28 | 1091.42 | 871.27 | 1072.26 |
| 600 | 3106.51 | 1712.02 | 1956.91 | 1487.66 | 1853.71 |
| 800 | 5164.52 | 2767.10 | 3165.58 | 2313.56 | 2973.59 |
| 1000 | 7938.60 | 4093.67 | 4701.81 | 3356.57 | 4344.08 |
| 1200 | 11492.65 | 5872.34 | 6782.97 | 4696.51 | 6224.35 |
| 1400 | 16152.59 | 8032.21 | 9377.17 | 6253.84 | 8550.08 |
| Geomean | 1.0000× | 1.8411× | 1.6020× | 2.1549× | 1.6975× |

NEON 07daddce measured locally on the same fixtures, GPU, wall
timer and main reference reached 2.0360× and 1.7100× by default
and 2.3487× and 1.8635× with `--approx` (8-bit then 16-bit).
Each branch used its own pinned cpp revision. Replacing just our
diffusion time at each length with NEON's measured time would
improve the four geomeans by 5.2%, 3.7%, 3.4% and 3.9%.
This estimates the size of the gap before any integration work.

#### AF3 control sweep

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 19 outputs in each of 28 cases matched cae29055.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 562.90 | 629.60 | 553.30 | 624.40 |
| 400 | 2683.30 | 1437.50 | 1674.50 | 1404.00 | 1638.80 |
| 600 | 5493.60 | 2891.15 | 3341.05 | 2515.90 | 3159.20 |
| 800 | 9790.20 | 5019.85 | 5820.50 | 4190.20 | 5437.05 |
| 1000 | 15623.00 | 7849.80 | 9116.65 | 6401.45 | 8380.15 |
| 1200 | 23465.00 | 11782.80 | 13719.70 | 9520.85 | 12512.15 |
| 1400 | 33648.50 | 16594.50 | 19360.40 | 13043.85 | 17596.05 |
| Geomean | 1.0000× | 1.9111× | 1.6536× | 2.2104× | 1.7573× |
| Change vs cae29055 | | -0.08% | +0.03% | -0.06% | -0.14% |

### Split the folded atom FFN down projection by output channel

The five-sample, 80-row atom FFN uses two consumer warpgroups.
Previously they split the 256 hidden channels in four chunks of
64. Each group accumulated all 128 output channels from two of
those chunks. The groups exchanged two 80 × 128 FP32 planes in
shared memory, then summed them in the residual update.

Keep the up projection and activation ownership. After both groups
write their hidden tiles, each group computes 64 output channels
using both tiles. The two FP32 accumulators per group retain the
original summation order, one for chunks 0 and 2, the other for
1 and 3. Add them in registers. A single shared output plane now
suffices. The two hidden tiles already have space in the existing
layout. A 256-thread barrier protects the reads before tile reuse.

The folded path always has two iterations per consumer. Unroll
both and let the first matrix product initialize its accumulator.
The linked kernel uses 168 registers with no stack or local memory.
Its 56 static HGMMA instructions cover both iterations. The old
loop executed its 24-instruction body twice after 8 attention
projection instructions. The number of products stays the same.

#### Isolated timing on H100 PCIe

```bash
ATOM_FFN_REF=89fd385e bash dev/probes/atom_tiles.sh
```

Rows include all five samples. Times in µs are geometric means
of four paths, with and without a mask and with and without the
half intermediate. Each path rotates six input sets and compares
the updated residual byte for byte before timing. The compute
floor uses 2 × rows × 128 × (128 + 3 × 256) at 743 TFLOP/s.
It excludes normalization, activation, traffic and synchronization.

| Five-sample rows | Prior µs | New µs | Speedup | Tensor floor µs | New / floor |
|---:|---:|---:|---:|---:|---:|
| 8000 | 14.52 | 13.09 | 1.109× | 2.47 | 5.30× |
| 16000 | 28.87 | 26.27 | 1.099× | 4.94 | 5.32× |
| 24000 | 43.65 | 40.17 | 1.087× | 7.41 | 5.42× |
| 32000 | 60.11 | 55.93 | 1.075× | 9.88 | 5.66× |
| 40000 | 81.97 | 77.04 | 1.064× | 12.35 | 6.24× |
| 48000 | 101.74 | 95.21 | 1.069× | 14.82 | 6.43× |
| 56000 | 119.36 | 107.04 | 1.115× | 17.29 | 6.19× |

All 28 comparisons matched. The first prototype with just the
fixed trip count and accumulator initialization gave 1.040× at
32,000 rows. Switching to paired shared stores with a 136-float
stride lost 13% at that size. The channel split also beat our
grouped 64-row single-block-per-SM kernel across seven additional
sizes from 8,000 to 56,480 rows. These measurements cover the
114-SM H100 PCIe. The dispatch thresholds are unchanged.

The standalone comparison builds the earlier kernel from the
specified revision using the current shared helpers and ABI.
For the prototype, compiling both kernels together took 19.99 s
with CUDA 12.8 and 13.79 s with `--split-compile=16`. The latter
is enabled for this comparison when supported. A short four-path
test at 32,000 rows took 1.27 s after obtaining the GPU lock.

#### Paired OpenBind-0 production measurements

Mean wall time at three recycles, 200 steps and five samples.
Alternate BAAB ABBA after warming both workers. At 1,400 tokens,
use one resident process at a time in ABBA order with two timed
requests each, to avoid changing available memory for the second
worker. All 19 files matched on each request. At 200 tokens the
first comparison was sensitive to one slow request, so repeat
with four times as many timed requests.

| Tokens | Mode | Calls per arm | Prior ms | New ms | Wall saved ms | Diffusion saved ms |
|---:|---|---:|---:|---:|---:|---:|
| 200 | 16-bit | 16 | 484.44 | 483.23 | 1.21 | 1.53 |
| 200 | 8-bit approx | 4 | 418.83 | 419.91 | -1.08 | -0.85 |
| 200 | 8-bit approx | 16 | 421.16 | 420.48 | 0.68 | 1.06 |
| 400 | 8-bit | 16 | 941.80 | 938.77 | 3.03 | 3.20 |
| 600 | 16-bit | 4 | 1949.66 | 1947.01 | 2.65 | 1.80 |
| 800 | 8-bit approx | 4 | 2301.82 | 2297.38 | 4.44 | 4.62 |
| 1000 | 16-bit approx | 4 | 4335.39 | 4325.60 | 9.80 | 9.15 |
| 1200 | 8-bit | 4 | 5872.16 | 5862.54 | 9.61 | 11.40 |
| 1400 | 8-bit approx | 4 | 6239.80 | 6237.50 | 2.31 | 3.20 |

For quick screening, zero recycles with all 200 steps and five
samples predicted the direction of the diffusion improvement at
200, 600, 800, 1,000 and 1,200 tokens. It missed the wall-time
direction at 1,200 and overstated the gain at 200. The reported
geomeans below use the full protocols.

#### OpenBind-0 seven-length sweep

H100 PCIe 350 W, CUDA 12.8. Resident wall time in ms, averaging
calls two and three for seed 1 with three recycles, 200 diffusion
steps and five samples. Main is 28175e1d. Relative to 89fd385e the
geomeans moved +0.05% and +0.17% by default and +0.03% and +0.32%
with `--approx`. These differences are small enough for timing
variation to matter. All 532 output files matched. AF2, EF2 and
AF3 gates passed. The ATP control matched all 123 files across
eight seeds with 40 samples and 0.0534 Å mean ligand bond RMSD.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 431.69 | 482.24 | 416.01 | 478.87 |
| 400 | 1643.77 | 937.76 | 1088.70 | 868.97 | 1067.16 |
| 600 | 3106.51 | 1710.14 | 1953.47 | 1513.07 | 1845.28 |
| 800 | 5164.52 | 2764.12 | 3163.97 | 2310.68 | 2933.31 |
| 1000 | 7938.60 | 4090.68 | 4698.94 | 3332.67 | 4331.02 |
| 1200 | 11492.65 | 5868.42 | 6770.09 | 4661.36 | 6237.19 |
| 1400 | 16152.59 | 8021.36 | 9371.45 | 6246.12 | 8547.25 |
| Geomean | 1.0000× | 1.8421× | 1.6048× | 2.1556× | 1.7029× |

#### AF3 seven-length sweep

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 532 outputs matched 89fd385e.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 559.80 | 629.00 | 551.60 | 619.70 |
| 400 | 2683.30 | 1433.70 | 1670.90 | 1398.00 | 1634.70 |
| 600 | 5493.60 | 2880.30 | 3331.80 | 2506.00 | 3148.90 |
| 800 | 9790.20 | 5012.55 | 5809.75 | 4183.75 | 5429.50 |
| 1000 | 15623.00 | 7841.15 | 9104.10 | 6395.55 | 8379.80 |
| 1200 | 23465.00 | 11787.90 | 13704.00 | 9499.30 | 12484.95 |
| 1400 | 33648.50 | 16589.25 | 19343.70 | 13059.20 | 17576.00 |
| Geomean | 1.0000× | 1.9150× | 1.6562× | 2.2151× | 1.7619× |
| Change vs 89fd385e | | +0.21% | +0.16% | +0.21% | +0.26% |

### Unroll four FP8 column transition slices

The two consumer warpgroups in `gout90::ring::goutTrans90K`
share four 16 KiB weight slots. Each of the four FP8 hidden
slices takes three slots, so a tile advances the producer by
12 slots and flips the barrier phase. Full unrolling exposes
the fixed slot order inside each tile. The producer still
streams the same weights and both groups accumulate in the
original order. The production kernel still uses 168 registers
with no stack or local memory.

NEON's resident W2 idea motivated a comparison on our layout
with FP16 output and gate projections. The fastest full W2
variant reused the pair buffer for gathered values after the
normalization loads. It reached 0.951× the original throughput
across 400, 800, 1,000 and 1,400 tokens. Keeping 16 or 32 KiB
resident reached at best 0.952× or 0.913×. Keep the two pair
buffers and separate gathered buffer. With those intact, FP8
unroll factors two and four gave 0.995× and 1.053× on the same
four warm sizes. In FP16, factors two, four and eight gave
0.9993×, 0.9967× and 1.0003× across all seven sizes. Leave
the FP16 loop unchanged.

The isolated probe uses the `--ring` path in
`dev/probes/toutgin90.sh` with the 0c5278c5 control, FP8
dispatch only, and `PROBE_COLD=1`. The two arms alternate
at the same addresses after a 128 MiB cache sweep. Every pair
output matched. Times in µs on H100 PCIe, CUDA 12.8. The
geometric mean gain was 1.0498×. The compute floor counts
65,536 half and 393,216 FP8 operations per padded pair at
743 and 1,391 TFLOP/s. It excludes memory transfers, scalar
work and synchronization.

| Tokens | Prior | Unrolled | Speedup | Compute floor | Time / floor |
|---:|---:|---:|---:|---:|---:|
| 200 | 40.48 | 37.79 | 1.071× | 15.43 | 2.45× |
| 400 | 146.48 | 138.54 | 1.057× | 59.34 | 2.33× |
| 600 | 326.10 | 309.50 | 1.054× | 135.30 | 2.29× |
| 800 | 596.32 | 553.62 | 1.077× | 237.37 | 2.33× |
| 1000 | 924.51 | 897.81 | 1.030× | 379.79 | 2.36× |
| 1200 | 1288.00 | 1250.14 | 1.030× | 541.20 | 2.31× |
| 1400 | 1765.30 | 1713.54 | 1.030× | 731.10 | 2.34× |

#### Alternating OB0 requests

Two resident workers ran the same seed after warming once each,
then took turns in BAABABBA order. A is 0c5278c5. All 19 output
files matched on every call. The five paired wall-time ratios
give a geometric mean of 1.0025×. The separate seven-size 8-bit
`--approx` sweep benefits from a slow prior 600-token wall
measurement (1,548 and 1,478 ms for two requests with internal
times of 1,452 and 1,450 ms). The paired comparison better
estimates the effect of this edit.

| Tokens | 8-bit mode | Prior ms | Unrolled ms | Trunk ms saved |
|---:|:---|---:|---:|---:|
| 400 | Approx | 866.96 | 862.84 | 2.00 |
| 600 | Default | 1693.05 | 1690.71 | 3.55 |
| 800 | Approx | 2302.25 | 2293.74 | 7.17 |
| 1000 | Default | 4086.82 | 4081.79 | 5.80 |
| 1200 | Approx | 4654.18 | 4647.49 | 5.00 |

#### OpenBind-0 seven-length sweep

H100 PCIe 350 W, CUDA 12.8. Resident wall time in ms, averaging
calls two and three for seed 1 with three recycles, 200 diffusion
steps, five samples and 1,024 MSA rows. Main is 28175e1d. Relative
to 0c5278c5 the 8-bit geomean improved 0.36% by default and 0.61%
with `--approx`. The 16-bit kernel is unchanged. All 532 output
files matched. AF2, EF2 and AF3 gates passed. The ATP control
matched all 123 files across eight seeds with 40 samples and
0.0534 Å mean ligand bond RMSD.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 428.81 | 481.09 | 412.85 | 477.11 |
| 400 | 1643.77 | 932.84 | 1087.32 | 869.76 | 1066.33 |
| 600 | 3106.51 | 1700.80 | 1949.20 | 1473.48 | 1845.11 |
| 800 | 5164.52 | 2753.01 | 3159.86 | 2303.44 | 2935.05 |
| 1000 | 7938.60 | 4089.83 | 4694.92 | 3329.05 | 4330.92 |
| 1200 | 11492.65 | 5858.02 | 6764.70 | 4648.92 | 6211.46 |
| 1400 | 16152.59 | 8009.31 | 9365.21 | 6232.39 | 8538.30 |
| Geomean | 1.0000× | 1.8487× | 1.6070× | 2.1687× | 1.7051× |

#### AF3 seven-length sweep

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 532 outputs matched 0c5278c5.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 558.90 | 629.40 | 550.40 | 620.40 |
| 400 | 2683.30 | 1426.60 | 1668.40 | 1391.50 | 1641.30 |
| 600 | 5493.60 | 2866.30 | 3329.85 | 2494.55 | 3145.10 |
| 800 | 9790.20 | 4993.15 | 5813.85 | 4167.95 | 5438.10 |
| 1000 | 15623.00 | 7834.00 | 9114.60 | 6386.65 | 8371.45 |
| 1200 | 23465.00 | 11764.10 | 13703.50 | 9494.60 | 12512.75 |
| 1400 | 33648.50 | 16566.85 | 19343.60 | 13014.75 | 17573.50 |
| Geomean | 1.0000× | 1.9204× | 1.6561× | 2.2216× | 1.7602× |
| Change vs 0c5278c5 | | +0.28% | -0.01% | +0.29% | -0.09% |

The sweeps used the 73b5ad9 C++ pin. The upstream 8ee1833 update
only removed retired help text. After rebuilding with 8ee1833,
all 1,680 CUDA text sections matched the timed build byte for
byte. Three internal symbol names differed in the string table.

### Share the 16-bit attention bias across pairs of rows

In `streamRows16_4x4K`, a query tile has the same pair bias
for all four rows. Assign each consumer warpgroup a query tile
and scale its four Q fragments locally. Load the bias from shared
memory, copy it in registers and issue independent QK products
for rows 0 and 1. Finish both PV products and reload the bias for
rows 2 and 3. This halves the shared bias loads for quads while
keeping two products in flight. Keeping all 16 bias words live
across the first pair spilled in the isolated build.

For triples, NEON's schedule (2606e525) assigns two warpgroups
each to the first and third queries. Each warpgroup does two
adjacent rows of its assigned query and one row of the middle
query. Each row keeps the original softmax and accumulation order.
WARP also uses query ownership in b982c036.

On the H100 PCIe, triples alone reached 1.019× and keeping a full
quad bias live reached 1.051× across 600–1,400 tokens with packed
K/V. Reloading for the second pair reached 1.053× packed and
1.054× unpacked. The default 16-bit exponential reached only
0.975× and 0.974× respectively, so use this schedule only in
the 16-bit `--approx` specialization. The 8-bit path is unchanged.

Each synthetic timing is the median of 32 batches of four calls
after four warm batches, alternating the order of the two kernels.
The packed 1,000-token timing includes the split schedule. The
1,400-token case uses row chunks of up to 360. All outputs matched
bitwise, including 33 additional packed and odd-length checks.
The ideal time counts QK and PV for four heads with 32 channels
and eight extra denominator columns at 743 TFLOP/s. It excludes
padding, softmax, data movement and synchronization.

| Tokens | Prior µs | Paired µs | Speedup | Ideal µs | Paired / ideal |
|---:|---:|---:|---:|---:|---:|
| 600 | 410.40 | 389.39 | 1.054× | 167.45 | 2.33× |
| 800 | 960.46 | 921.82 | 1.042× | 396.92 | 2.32× |
| 1000 | 1773.75 | 1674.50 | 1.059× | 775.24 | 2.16× |
| 1200 | 2926.72 | 2782.76 | 1.052× | 1339.61 | 2.08× |
| 1400 | 4809.48 | 4549.00 | 1.057× | 2127.25 | 2.14× |

The production build uses 96 registers and zero stack and local
memory for all 40 compiled variants, as before.

#### Alternating OB0 requests

Two resident workers ran one warmup each and then BAABABBA
with the same seed. A is the previous timed build, whose CUDA
code matches 2c996478. All 19 files matched on every call.
The wall-time geometric mean was 1.0050×. At 800 tokens the
trunk improved but wall time rose. The four new wall times
were 2,884.3, 2,947.6, 2,903.7 and 2,900.9 ms.

| Tokens | Prior ms | Paired ms | Trunk ms saved |
|---:|---:|---:|---:|
| 600 | 1824.32 | 1815.23 | 8.40 |
| 800 | 2902.48 | 2909.12 | 5.25 |
| 1000 | 4325.06 | 4286.00 | 32.80 |
| 1200 | 6212.34 | 6160.68 | 43.72 |

#### OB0 wall time across seven lengths

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 1, three recycles, 200 diffusion steps, five samples and 1,024
MSA rows. Mean of two timed calls after one warmup. Main is
28175e1d. Relative to the prior sweep, 16-bit `--approx` gained
0.72%. The three unaffected modes varied by at most 0.21%.
All 532 outputs matched the prior sweep. The ATP control matched
123 files across eight seeds with 40 samples and 0.0534 Å mean
ligand bond RMSD. AF2, EF2 and AF3 gates passed.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 429.57 | 482.32 | 419.17 | 472.83 |
| 400 | 1643.77 | 934.39 | 1088.77 | 872.22 | 1062.09 |
| 600 | 3106.51 | 1703.45 | 1950.91 | 1474.00 | 1837.64 |
| 800 | 5164.52 | 2754.35 | 3158.89 | 2293.99 | 2921.47 |
| 1000 | 7938.60 | 4090.22 | 4696.66 | 3327.55 | 4291.17 |
| 1200 | 11492.65 | 5867.13 | 6771.51 | 4651.50 | 6151.94 |
| 1400 | 16152.59 | 8018.29 | 9375.32 | 6232.47 | 8458.17 |
| Geomean | 1.0000× | 1.8465× | 1.6054× | 2.1642× | 1.7173× |

#### AF3 seven-length sweep

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 532 outputs matched 2c996478.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 559.80 | 627.60 | 551.90 | 620.10 |
| 400 | 2683.30 | 1429.00 | 1667.90 | 1391.90 | 1644.30 |
| 600 | 5493.60 | 2864.40 | 3331.50 | 2492.65 | 3133.80 |
| 800 | 9790.20 | 4995.40 | 5817.25 | 4158.25 | 5402.45 |
| 1000 | 15623.00 | 7838.85 | 9124.95 | 6381.95 | 8284.65 |
| 1200 | 23465.00 | 11777.10 | 13709.25 | 9484.15 | 12343.65 |
| 1400 | 33648.50 | 16580.20 | 19357.00 | 13019.80 | 17379.95 |
| Geomean | 1.0000× | 1.9189× | 1.6561× | 2.2221× | 1.7713× |
| Change vs 2c996478 | | -0.08% | -0.00% | +0.02% | +0.63% |

### Share the packed FP8 attention bias across row pairs

Apply the 16-bit query assignment above to `streamRows8_4x4K`
when both packed K/V and transposed V are active. This path
runs in 8-bit `--approx` on the 114-SM H100 at multiples of
four from 580 through 1,400 tokens. The producer rotates three
K/V stages independently of the two Q slots. Each consumer uses
its slot offset for every Q descriptor, advances the K descriptor
by 128 units per row and advances V by 512 bytes per row within
each group of eight channels. A group signals Q reuse only after
its last QK product completes.

The synthetic OB0 probe alternated two kernels in batches of four
calls, discarded four warmup batches and took the median of the
remaining 32 per arm. Three-query items alone gave 1.005×, four-query
items alone gave 1.037× and combining them gave 1.059× against
the prior schedule in separate runs. The 1,000-token case uses
the split grid. All five cases use the entire row range in one
launch. The 1,400-token case disables bias L2 promotion.

Ideal time counts QK and PV for four heads, 32 channels and
eight extra denominator columns at 1,391 TFLOP/s. It excludes
padding, softmax, data movement and synchronization.

| Tokens | Prior µs | Paired µs | Speedup | Ideal µs | Paired / ideal |
|---:|---:|---:|---:|---:|---:|
| 600 | 296.35 | 282.70 | 1.048× | 89.44 | 3.16× |
| 800 | 626.44 | 599.48 | 1.045× | 212.01 | 2.83× |
| 1000 | 1161.88 | 1088.46 | 1.067× | 414.09 | 2.63× |
| 1200 | 1987.10 | 1856.19 | 1.071× | 715.55 | 2.59× |
| 1400 | 3146.97 | 2958.14 | 1.064× | 1136.26 | 2.60× |

Both denominator scales (1/32 and 1/16) matched the prior kernel
bit for bit at all 206 eligible packed lengths, including the split
grid, for 412 synthetic comparisons. All eight isolated variants
had zero spill loads and stores. All 56 production variants of
`streamRows8_4x4K` still use 96 registers and zero stack or local
memory.

#### Alternating OB0 requests

Two resident workers ran one warmup each and then BAABABBA
with the same seed. A is 93ec0940. All 19 files matched on
every call. The five wall-time ratios give a geometric mean of
1.0046×. At 1,000 tokens the mean internal time fell by 17.25 ms
while wall time fell by only 4.45 ms. The latter includes a
3,343.2 ms call alongside three calls near 3,301 ms.

| Tokens | Prior ms | Paired ms | Trunk ms saved |
|---:|---:|---:|---:|
| 600 | 1459.69 | 1455.12 | 3.68 |
| 800 | 2281.30 | 2275.04 | 6.98 |
| 1000 | 3315.98 | 3311.53 | 15.78 |
| 1200 | 4651.48 | 4613.34 | 32.15 |
| 1400 | 6232.66 | 6185.54 | 48.12 |

#### OB0 wall time across seven lengths

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 1, three recycles, 200 diffusion steps, five samples and 1,024
MSA rows. Mean of two timed calls after one warmup. Main is
28175e1d. Relative to 93ec0940, 8-bit `--approx` gained 0.53%.
The five affected lengths gained 0.41% in this sweep. The first
two sizes use a different kernel, so their gains also reflect
run-to-run variation. The unchanged 16-bit `--approx` mode measured
0.36% slower. All 532 outputs matched 93ec0940. The ATP control
matched 123 files across eight seeds with 40 samples and 0.0534 Å
mean ligand bond RMSD. AF2, EF2 and AF3 gates passed.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 428.42 | 480.93 | 414.32 | 477.97 |
| 400 | 1643.77 | 937.02 | 1086.83 | 867.65 | 1066.40 |
| 600 | 3106.51 | 1705.89 | 1951.09 | 1473.65 | 1839.21 |
| 800 | 5164.52 | 2757.12 | 3166.47 | 2296.47 | 2923.41 |
| 1000 | 7938.60 | 4089.49 | 4701.66 | 3309.33 | 4306.54 |
| 1200 | 11492.65 | 5869.17 | 6780.73 | 4615.36 | 6166.50 |
| 1400 | 16152.59 | 8019.17 | 9379.28 | 6183.98 | 8481.77 |
| Geomean | 1.0000× | 1.8457× | 1.6053× | 2.1757× | 1.7112× |

#### AF3 seven-length sweep

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 532 outputs matched 93ec0940.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 559.90 | 628.90 | 543.10 | 627.20 |
| 400 | 2683.30 | 1430.50 | 1669.20 | 1385.60 | 1652.10 |
| 600 | 5493.60 | 2871.15 | 3333.00 | 2484.80 | 3130.70 |
| 800 | 9790.20 | 4993.55 | 5818.70 | 4157.70 | 5407.35 |
| 1000 | 15623.00 | 7838.15 | 9124.30 | 6342.70 | 8301.05 |
| 1200 | 23465.00 | 11778.40 | 13705.40 | 9406.60 | 12361.80 |
| 1400 | 33648.50 | 16588.50 | 19344.05 | 12912.10 | 17412.90 |
| Geomean | 1.0000× | 1.9179× | 1.6555× | 2.2369× | 1.7659× |
| Change vs 93ec0940 | | -0.05% | -0.04% | +0.67% | -0.30% |

### Score up to five samples concurrently on AVX-512 hosts

At 200 tokens, sample ranking can extend past the GPU confidence
heads. Adapt NEON's `scoresfast.cuh` from 4bb035a7 to process
16 surface points at once. The original scorer runs at most two
scores at a time in this pipeline and assigns threads to atoms.
Here each sample uses at most four threads, bounded by the reported
thread count divided by the batch size. The five samples can run
concurrently with the heads. Keep the existing two-slot confidence
readback and join every score and file write before returning.

Use this path on eligible AF3 and OpenBind-0 fast folds with
pipelined confidence readback, two to five samples in the batch
and at least two hardware threads per sample. It requires GCC
on x86-64 with AVX-512F. Other configurations retain the existing
scorer. Set `AF3_DISABLE_BATCH_SCORE=1` for the control.

The surface calculation uses the same 401 points. For each group of
16, keep one bit per exposed point and stop testing neighbors once
all bits clear. Test point 401 separately. A table of repeated sums
keeps the original addition order for the surface weight. NVCC 12.8
warns about the host GCC optimization pragma. The production x86
instructions have separate vector multiplies and adds.

On the EPYC 9334 host, a CPU-only test scored five copies of the
same saved ATP complex with 5,337 atoms. Eight alternating batches
averaged 33.87 ms with the original scorer, 9.80 ms with the NEON
four-lane version, 7.19 ms with eight lanes and 6.92 ms with 16.
The last three used up to four threads per sample. These times
include clashes and disorder on all chains. No GPU kernel changed.

Compare all per-residue accessibilities and the final two scores
on saved PDBs, with small perturbations and with overlapping atoms.
All 40 ATP samples passed all three cases.

```bash
nvcc -arch=sm_90a -O1 -std=c++17 --use_fast_math dev/probes/scorebatch.cu \
  -lcublas -lcublasLt -ldl -o /tmp/check-scorebatch
/tmp/check-scorebatch "$dir"/lig_seed*_sample*.pdb
```

#### Paired OB0 requests

Two workers ran the same executable with batch scoring disabled by the
environment switch for A. After one warmup each they ran BAABABBA
three times through 400 tokens and once elsewhere. All 19 outputs
matched a9834542 every time. The final column subtracts the changes
in trunk, diffusion and confidence from the internal time saved.
It includes host work and other overhead. Only the 200-token cases
showed a clear reduction in this residual. The 400 and 800 wall
averages include slow control requests of 990.6 and 2,372.1 ms.

| Tokens | Mode | Control ms | Batch ms | Wall saved ms | Residual saved ms |
|---:|:---|---:|---:|---:|---:|
| 200 | 8-bit approx | 416.42 | 409.47 | 6.95 | 5.13 |
| 200 | 16-bit default | 476.99 | 473.50 | 3.49 | 2.81 |
| 400 | 8-bit default | 939.55 | 931.93 | 7.62 | 0.20 |
| 800 | 8-bit approx | 2320.08 | 2294.07 | 26.01 | 0.58 |
| 1400 | 8-bit approx | 6179.03 | 6180.58 | -1.55 | 0.26 |

#### OB0 wall time across seven lengths

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 1, three recycles, 200 diffusion steps, five samples and 1,024
MSA rows. Mean of two timed calls after one warmup. Main is
28175e1d. Relative to a9834542 the two default modes gained 0.16%
and 0.12%. Approximate 8-bit and 16-bit measured 0.03% and 0.12%
slower. The paired 200-token gain motivates keeping this change.
All 532 outputs matched a9834542. The ATP control matched 123
files across eight seeds with 40 samples and 0.0534 Å mean ligand
bond RMSD. AF2, EF2 and AF3 gates passed.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 425.65 | 480.92 | 410.95 | 476.01 |
| 400 | 1643.77 | 935.11 | 1088.72 | 868.00 | 1069.98 |
| 600 | 3106.51 | 1706.06 | 1950.04 | 1471.15 | 1841.03 |
| 800 | 5164.52 | 2752.66 | 3158.58 | 2325.34 | 2926.42 |
| 1000 | 7938.60 | 4083.80 | 4691.53 | 3307.74 | 4329.54 |
| 1200 | 11492.65 | 5866.27 | 6763.86 | 4616.16 | 6172.93 |
| 1400 | 16152.59 | 8026.08 | 9358.21 | 6180.79 | 8486.06 |
| Geomean | 1.0000× | 1.8487× | 1.6071× | 2.1750× | 1.7092× |

#### AF3 seven-length sweep

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 532 outputs matched a9834542.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 558.60 | 627.40 | 540.10 | 623.90 |
| 400 | 2683.30 | 1431.00 | 1670.90 | 1381.50 | 1652.90 |
| 600 | 5493.60 | 2869.15 | 3355.45 | 2481.85 | 3130.60 |
| 800 | 9790.20 | 4988.90 | 5814.95 | 4149.60 | 5407.85 |
| 1000 | 15623.00 | 7840.70 | 9101.60 | 6343.50 | 8305.70 |
| 1200 | 23465.00 | 11765.55 | 13688.25 | 9411.55 | 12368.75 |
| 1400 | 33648.50 | 16578.85 | 19334.75 | 12905.55 | 17420.05 |
| Geomean | 1.0000× | 1.9192× | 1.6554× | 2.2406× | 1.7667× |
| Change vs a9834542 | | +0.07% | -0.01% | +0.16% | +0.05% |

### Scale diffusion QKVG by input row and output channel

NEON's full FP8 QKVG experiment suggested extending the mixed
projection to the Q and K panels. ASTRA uses one 144 × 192 tile
with a producer warpgroup and three consumer warpgroups. Sweep
row tiles first so adjacent CTAs share the weights. Fetch both
channel scales and 18 pairs of row scales before the first MMA.
The four-stage pipeline consumes six 128-channel panels. Apply
both scales to the FP32 accumulator before writing Q, K and gate
in half. The transposed V store converts directly from FP32 to
E4M3. Rounding through half changes some values in the synthetic
reference.

This runs only on OpenBind-0 protein jobs with FP8 and `--approx`
on the 114-SM Hopper. Reuse the mixed projection's dispatch for
five samples, compact residuals, aligned strides and 14, 21, 28,
35, 42 or 49 row tiles. The first block retains the half projection.
Subsequent blocks pack normalized activations directly into E4M3
with a maximum of 416 per row. Cache the weights with the same
scale rule per output channel. Set `AF3_DISABLE_SCALED_QKV=1`
to restore the mixed projection and its FP16 activation write.

At 1,400 tokens, 49 × 144 padded rows, the FP8 tensor floor is
23.94 µs at 1,391 TFLOP/s for K = 768 and N = 3,072. The synthetic
kernel took 51.22 µs (2.14× the floor) versus 64.45 µs mixed.
It averaged 1.230× over mixed from 400 to 1,400 by 200. This is
a projection-only test with transposed V, varying power-of-two
scales and 24 input and weight buffers. Eight variants built and
ran in 19 seconds. All matched cuBLAS on representable synthetic
inputs, including V, sample boundaries and padding.

#### Paired resident OB0 wall time

Each worker warmed once, then ran BAABABBA across two workers
using the same binary. A disables the scaled projection. Both use
five samples, 200 steps, seed 1 and 1,024 MSA rows. Values are
means in ms over four calls per arm. The 400-token ten-recycle
control includes one 1,441.9 ms request. Independent ten-recycle
sweeps run at different times showed a slower trunk and no overall
gain at the three sizes, so use the paired data to isolate this change.

At 3 recycles the paired wall speedup was 1.0223× over the 6 measured sizes.

At 10 recycles the paired wall speedup was 1.0173× over the 3 measured sizes.

| Recycles | Tokens | Mixed | Scaled | Wall saved | Diffusion saved |
|---:|---:|---:|---:|---:|---:|
| 3 | 400 | 870.19 | 844.15 | 26.04 | 24.38 |
| 3 | 600 | 1474.29 | 1438.98 | 35.31 | 37.1 |
| 3 | 800 | 2284.59 | 2234.36 | 50.23 | 52.38 |
| 3 | 1000 | 3308.94 | 3240.36 | 68.58 | 63.9 |
| 3 | 1200 | 4620.64 | 4543.37 | 77.27 | 80.35 |
| 3 | 1400 | 6171.81 | 6065.23 | 106.58 | 103.2 |
| 10 | 400 | 1392.45 | 1351.79 | 40.66 | 19.15 |
| 10 | 800 | 4104.91 | 4051.49 | 53.42 | 50.4 |
| 10 | 1400 | 12593.78 | 12485.99 | 107.79 | 98.3 |

#### OB0 accuracy

At three recycles, average five samples for each of seeds 1–8.
Deltas below are scaled minus 6c534c9e. SD is the standard deviation
of the eight control means. Confidence shifts can be systematic even
when small relative to the spread of single predictions.


| Tokens | pLDDT SD | Δ pLDDT | pTM SD | Δ pTM | ipTM SD | Δ ipTM |
|---:|---:|---:|---:|---:|---:|---:|
| 400 | 0.2431 | -0.0862 | 0.0091 | -0.0090 | 0.0211 | -0.0118 |
| 600 | 0.3014 | -0.0452 | 0.0071 | -0.0090 | 0.0129 | -0.0183 |
| 800 | 0.3261 | +0.1062 | 0.0062 | -0.0093 | 0.0090 | -0.0125 |
| 1000 | 0.4621 | +0.2609 | 0.0064 | -0.0058 | 0.0071 | -0.0085 |
| 1200 | 0.4637 | +0.2392 | 0.0018 | -0.0048 | 0.0026 | -0.0052 |
| 1400 | 0.4319 | +0.3729 | 0.0015 | -0.0045 | 0.0023 | -0.0052 |

Relative to main a5678072 on the same three-recycle inputs, mean
pLDDT increased by 0.24–0.60, pTM changed by −0.0065 to +0.0013
and ipTM by −0.0090 to +0.0093. The decreases at longer lengths
can exceed one SD of the five-sample means. These are repeated-chain
protein inputs with low interface confidence. The changes do not
establish accuracy on high-confidence complexes. Keep the path
opt-in through `--approx`.

The ten-recycle structure test used `dev/seedspread.py` with
a5678072 as reference, anchor seed 42, then seeds 1–12 × five
samples. At 600 tokens the whole-complex median Cα RMSD to the
anchor was 15.179 Å vs 15.144 Å, p = 0.491. At 800 it was 17.029 Å
vs 15.836 Å, p = 0.088. Both passed, including individual chains
(median 1.239 vs 1.384 Å and 1.353 vs 1.496 Å). At 261 tokens
the one-sided Mann–Whitney check failed at p = 0.045, median
0.324 vs 0.281 Å. This input cannot select the new kernel. The
previous commit produced the same failure and all 60 PDBs were
byte-identical between builds.

Ligands bypass these protein-only kernels. The ATP controls used
eight seeds × five samples each. At 692 tokens all 123 files
matched 6c534c9e. At 600 tokens the mean ligand bond RMSD remained
0.0512 Å. Alternating lengths and modes on one resident worker
matched 114 files from separate workers. Disabling programmatic
dependent launch matched 76 files at 400, 600, 800 and 1,400 tokens.
Each consumer calls `griddepcontrol.wait` before reading the row
scales. Only the immutable weight tile loads before that wait.

#### OB0 seven-length sweep

H100 PCIe 350 W, CUDA 12.8. Resident PDB wall time in ms, seed 1,
three recycles, 200 diffusion steps, five samples and 1,024 MSA
rows. Mean of two timed calls after one warmup. The speed baseline
is 28175e1d. The six affected 8-bit approximate cases changed
outputs. All 418 files outside those cases matched 6c534c9e.
The default 16-bit wall geomean fell by 0.51%. At 400 tokens one
request took 1,157.7 ms wall despite 1,069.1 ms internal time. Keep
both observations. AF2, EF2 and AF3 gates and 39 unit tests passed.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 425.24 | 479.45 | 414.20 | 477.90 |
| 400 | 1643.77 | 938.18 | 1123.78 | 848.94 | 1069.79 |
| 600 | 3106.51 | 1707.05 | 1951.59 | 1433.21 | 1841.43 |
| 800 | 5164.52 | 2755.23 | 3163.85 | 2242.33 | 2925.11 |
| 1000 | 7938.60 | 4085.33 | 4691.07 | 3244.40 | 4311.63 |
| 1200 | 11492.65 | 5869.66 | 6790.29 | 4561.13 | 6165.84 |
| 1400 | 16152.59 | 8030.12 | 9367.78 | 6073.71 | 8464.14 |
| Geomean | 1.0000× | 1.8473× | 1.5989× | 2.2144× | 1.7103× |

#### AF3 seven-length sweep

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 532 outputs matched 6c534c9e.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 557.60 | 625.20 | 542.10 | 627.10 |
| 400 | 2683.30 | 1432.10 | 1671.30 | 1388.20 | 1654.30 |
| 600 | 5493.60 | 2873.90 | 3333.35 | 2487.15 | 3143.25 |
| 800 | 9790.20 | 5032.40 | 5812.75 | 4152.60 | 5403.40 |
| 1000 | 15623.00 | 7832.00 | 9108.55 | 6332.25 | 8304.85 |
| 1200 | 23465.00 | 11763.75 | 13697.10 | 9417.60 | 12362.65 |
| 1400 | 33648.50 | 16561.95 | 19357.45 | 12901.95 | 17398.80 |
| Geomean | 1.0000× | 1.9173× | 1.6572× | 2.2374× | 1.7648× |
| Change vs 6c534c9e | | -0.10% | +0.11% | -0.14% | -0.11% |

### Share one softmax across PAE and TM scores

The confidence head needs three expectations from the same
64 aligned-error logits. Reuse NEON's 07daddce single-pass idea.
A half warp reads one row contiguously into shared memory. Pad
the row to 17 float4 values to distribute adjacent rows across
banks. After the barrier, each thread reads a row and accumulates
all three sums in the original bin order. Masked chain IDs still
yield a zero chain score. Chunk offsets only affect chain lookup.

Use this on Hopper with the fast confidence head when PDE and
the extra other-chain table are absent. Set `AF3_DISABLE_PAE_TM=1`
to use the original two kernels. No new approximation is involved.
The sharded gather keeps its existing path.

#### Reproduce the kernel check

Extract the kernels into a temporary header to avoid compiling
the full model. The probe checks every output byte, including
unchanged padding. For large inputs it times a single chunk of
524,288 pairs at the last possible offset.

```bash
d=$(mktemp -d)
sed -n '/^__global__ void tmChainK(/,/^inline LF_TLS bool CONF_HALF/{ /^inline LF_TLS bool CONF_HALF/!p; }' \
  af3/src/confidence.cuh > "$d/pae_tm_kernels.cuh"
nvcc -arch=sm_90a -O1 -std=c++17 --use_fast_math -I"$d" \
  dev/probes/pae_tm.cu -o "$d/pae_tm"
"$d/pae_tm"
```

All 13 cases matched, including the 2,048 and 4,096 token offsets.
At 1,400 tokens the last window took 87.67 µs vs 513.73 µs for
the two kernels. Reading 128 MiB of logits at 1.949 TB/s takes
68.87 µs, a read-only floor. The fused kernel took 1.27× that time.
Most of the gain comes from fusion. A separate trial at this size
measured 90.97 µs with direct float4 loads, 87.79 µs with the
64-row shared tile, and 86.49 µs with WARP's 32-row asynchronous
tile. At 40,000 pairs the respective times were 9.83, 6.67 and
7.22 µs. Keep the ordinary shared loads for simplicity.

#### Paired wall tests

Each arm used the same executable with the switch above controlling
the reduction. Warm each worker once, then run BAABABBA. All files
matched 6b13e5b5. Positive savings in ms favor the fused version.
At 1,400 tokens both models saved about 3 ms in confidence. Trunk
and diffusion noise is often larger than the total saving, especially
at shorter lengths. The 200-token OB0 gain came from the trunk.

| Model | Tokens | Mode | Separate wall | Fused wall | Confidence saved | Wall saved |
|---|---:|---|---:|---:|---:|---:|
| OB0 | 200 | 8-bit default | 429.45 | 425.86 | -0.08 | 3.59 |
| OB0 | 400 | 8-bit approx | 839.32 | 840.33 | 0.3 | -1.01 |
| OB0 | 600 | 16-bit default | 1952.85 | 1953.46 | 0.8 | -0.61 |
| OB0 | 800 | 8-bit default | 2728.05 | 2728.18 | 1.1 | -0.13 |
| OB0 | 1000 | 8-bit approx | 3242.84 | 3239.59 | 0.62 | 3.25 |
| OB0 | 1200 | 16-bit approx | 6174.49 | 6166.39 | 1.73 | 8.1 |
| OB0 | 1400 | 8-bit approx | 6083.97 | 6081.34 | 3.05 | 2.62 |
| AF3 | 400 | 8-bit default | 1436.64 | 1435.28 | 0.03 | 1.36 |
| AF3 | 800 | 8-bit approx | 4193.56 | 4190.48 | 0.33 | 3.08 |
| AF3 | 1400 | 8-bit approx | 12990.34 | 12988.28 | 2.97 | 2.06 |

#### OB0 seven-length sweep

H100 PCIe 350 W, CUDA 12.8. Resident PDB wall time in ms, seed 1,
three recycles, 200 diffusion steps, five samples and 1,024 MSA
rows. Mean of two timed calls after one warmup. Main is 28175e1d.
All 532 outputs and all 123 ATP control files matched 6b13e5b5.
AF2, EF2 and AF3 gates and 39 unit tests passed. The measured
geomean gains were 0.15%, 0.38%, 0.16% and 0.14% in column
order. The 16-bit control had a slow wall request at 400 tokens
in the previous sweep, so the 0.38% includes that variation.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 425.33 | 481.19 | 410.03 | 476.39 |
| 400 | 1643.77 | 934.94 | 1089.89 | 850.16 | 1066.12 |
| 600 | 3106.51 | 1703.24 | 1952.53 | 1435.33 | 1839.82 |
| 800 | 5164.52 | 2753.52 | 3167.21 | 2245.82 | 2922.63 |
| 1000 | 7938.60 | 4085.68 | 4701.86 | 3241.44 | 4304.55 |
| 1200 | 11492.65 | 5862.47 | 6766.43 | 4536.71 | 6171.72 |
| 1400 | 16152.59 | 8002.39 | 9366.52 | 6077.82 | 8460.31 |
| Geomean | 1.0000× | 1.8501× | 1.6050× | 2.2180× | 1.7126× |

#### AF3 seven-length sweep

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 532 outputs matched 6b13e5b5.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 556.70 | 627.10 | 538.90 | 625.10 |
| 400 | 2683.30 | 1429.20 | 1669.70 | 1386.40 | 1651.30 |
| 600 | 5493.60 | 2866.45 | 3333.75 | 2490.75 | 3129.85 |
| 800 | 9790.20 | 4992.10 | 5826.40 | 4164.05 | 5403.85 |
| 1000 | 15623.00 | 7838.30 | 9116.75 | 6335.40 | 8300.90 |
| 1200 | 23465.00 | 11812.45 | 13701.00 | 9401.45 | 12367.60 |
| 1400 | 33648.50 | 16553.65 | 19338.55 | 12893.20 | 17388.30 |
| Geomean | 1.0000× | 1.9200× | 1.6561× | 2.2390× | 1.7673× |
| Change vs 6b13e5b5 | | +0.14% | -0.07% | +0.07% | +0.14% |

### Align short diffusion bias rows to 64 bytes

At 193–200 tokens the original FP16 bias pitch was 200 entries.
An alternating row started halfway through a 32-byte sector.
Pad the pitch to 224 on the 114-SM Hopper for 16 heads. Both
memory estimators and the producer use the same stride helper.
At 200 tokens, 24 blocks and 16 heads, this adds 3,686,400 bytes
when all bias blocks are resident. Set `AF3_DISABLE_SHORT_BIAS_ALIGN=1`
to compare with the previous layout. WARP independently uses
32-half alignment through 288 tokens on GH200 (5b009821).

The initial experiment replaced the L-shaped groups with five
blocks of three full query tiles and two blocks for the short
queries. That reduced K/V loads but the three-sample tail block
was expensive. Keep the existing seven-block schedule. Use
`bash dev/probes/tok112.sh` to compare all output bytes at
193–208 tokens in four modes, including the new padding at
193–200. The random sequence is independent of the pitch.

#### Short attention probe

At 200 tokens the grouped schedule executes 818 million tensor
operations. At 743 TFLOP/s the floor is 1.10 µs. A busy block
requests 169,984 bytes, or 2.30 µs at 74 GB/s per SM from L2.
The padded rows reduce sector traffic while requesting the same
payload. The table gives median times in µs over five runs of
the isolated kernel with repeated graph replay.

| Output | Packed math | Pitch 200 | Pitch 224 | Multiple of L2 floor |
|---|---|---:|---:|---:|
| FP16 | no | 8.419 | 7.643 | 3.32× |
| E4M3 | no | 8.233 | 7.487 | 3.26× |
| FP16 | yes | 7.672 | 6.876 | 2.99× |
| E4M3 | yes | 7.714 | 6.924 | 3.01× |

#### Matched runs at 200 tokens

One warm call per arm, then BAAB ABBA three times using the same
binary with alignment disabled (A) or enabled (B). Wall columns
are medians in ms from 12 calls per arm rounded to 0.1 ms.
Diffusion and total savings are differences of means from the
internal timers. Positive values indicate faster runs. An OB0
8-bit approximate control took 483.1 ms, so the 10.62 ms mean
wall saving overstates the improvement. All 19 outputs matched
d991a8d5 on every request.

| Model | Mode | Old wall | New wall | Diffusion saved | Total saved |
|---|---|---:|---:|---:|---:|
| OB0 | 8-bit | 421.00 | 417.00 | 3.52 | 4.32 |
| OB0 | 16-bit | 480.90 | 478.95 | 1.56 | 1.61 |
| OB0 | Approx 8-bit | 411.15 | 407.00 | 3.28 | 3.51 |
| OB0 | Approx 16-bit | 474.75 | 471.10 | 2.32 | 2.51 |
| AF3 | 8-bit | 559.40 | 557.50 | -0.08 | -0.44 |
| AF3 | 16-bit | 636.05 | 633.70 | 1.7 | 2.53 |
| AF3 | Approx 8-bit | 551.45 | 549.05 | 2.75 | 2.69 |
| AF3 | Approx 16-bit | 632.00 | 629.90 | 1.11 | 0.98 |

AF3 8-bit had a 596.5 ms aligned request in the first comparison.
Repeating with 20 timed calls per arm in ABBA BAAB order saved
2.89 ms in diffusion, 2.42 ms in total and 1.99 ms in mean wall time.

#### OB0 seven-length sweep

H100 PCIe 350 W, CUDA 12.8. Resident PDB wall times in ms against
28175e1d. Seed 1, three recycles, 200 diffusion steps, five samples,
1,024 MSA rows. Average calls two and three. Only 200 tokens uses
the new pitch among these sizes. Variation elsewhere reflects
run-to-run noise.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 423.54 | 478.94 | 408.90 | 472.66 |
| 400 | 1643.77 | 934.96 | 1089.36 | 845.36 | 1065.88 |
| 600 | 3106.51 | 1705.22 | 1951.49 | 1432.69 | 1838.27 |
| 800 | 5164.52 | 2755.48 | 3167.03 | 2240.97 | 2918.50 |
| 1000 | 7938.60 | 4107.04 | 4704.94 | 3243.71 | 4289.48 |
| 1200 | 11492.65 | 5869.72 | 6781.79 | 4538.90 | 6153.49 |
| 1400 | 16152.59 | 8033.61 | 9375.33 | 6071.23 | 8494.29 |
| Geomean | 1.0000× | 1.8480× | 1.6055× | 2.2219× | 1.7157× |

All 532 OB0 outputs and 123 ATP control files matched d991a8d5.
AF2, EF2 and AF3 gates and 39 unit tests passed.

#### AF3 seven-length sweep

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 532 outputs matched d991a8d5.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 555.80 | 624.40 | 536.90 | 622.20 |
| 400 | 2683.30 | 1430.50 | 1670.40 | 1385.50 | 1651.30 |
| 600 | 5493.60 | 2873.90 | 3337.80 | 2482.85 | 3129.75 |
| 800 | 9790.20 | 5002.30 | 5828.70 | 4175.65 | 5401.40 |
| 1000 | 15623.00 | 7849.75 | 9136.65 | 6339.15 | 8286.75 |
| 1200 | 23465.00 | 11784.25 | 13724.80 | 9384.70 | 12357.90 |
| 1400 | 33648.50 | 16583.55 | 19340.75 | 12872.40 | 17394.55 |
| Geomean | 1.0000× | 1.9187× | 1.6557× | 2.2414× | 1.7692× |
| Change vs d991a8d5 | | -0.07% | -0.02% | +0.11% | +0.10% |

### Specialize atom QKV after the residual update

NEON's X130 measurements highlighted occupancy in atom projections.
Our FP16 QKV path already fits two blocks per SM. Keep the two
warpgroups, the order of the FP32 accumulations and the five-sample
layout. When the preceding layer has already added the residual,
the projection can load both sets of conditioning values immediately.
Use complete 64-row input tiles and let each warp store a 16 × 16
half patch with one stmatrix.x4 instruction. The low three row bits
still select the XOR permutation used by the output reads.

The grouped path has five samples and 18,560–57,600 total atom rows
on a 114-SM Hopper. Every warp covers eight consecutive rows in
order with the sample index varying fastest. A full warp always touches
two positions and touches a third only when its first sample index
is 3 or 4. Retain the third-load predicate. Pre-normalized inputs
and pending updates retain the old kernel. Set
`AF3_DISABLE_FOLDED_QKV=1` to restore it everywhere.

The atom count per sample is a multiple of 32. If the last block
has only 32 rows, move its input back by 32 rows. Compute the full
tile, then skip the first two warps of each warpgroup during staging
and stores. No other warp reads those slots. The overlap is safe
because this specialization only reads the activation, and every
output row has exactly one writer. A separate template keeps the
shift and write checks out of the full-tile path. Predicating loads
per warp instead lost up to 9% at 48,160 rows.

#### Kernel comparison

Run `ATOM_GROUP=qkvfold bash dev/probes/atom_tiles.sh`. All 56
comparisons matched byte for byte with six rotating input sets.
Path 7 has no pending residual. Times below are µs for path 7 at
the indicated row counts. Matrix stores alone
were flat or slower in the earlier probe. Starting the K/V product
before draining Q/G also lost the gain.

The tensor floor is four 128 × 128 projections per padded atom at 743
TFLOP/s. The ideal streaming floor assumes 512 input bytes,
1,024 output bytes and 2,048 conditioning bytes shared across
five samples per atom, at 1.949 TB/s. It excludes cache reuse
between launches, synchronization, weight loads and normalization.

| Atom rows | Before | After | Speedup | Tensor floor | Stream floor | Multiple of stream floor |
|---:|---:|---:|---:|---:|---:|---:|
| 18560 | 25.776 | 23.275 | 1.107× | 3.27 | 18.53 | 1.26× |
| 18720 | 25.908 | 23.998 | 1.080× | 3.31 | 18.69 | 1.28× |
| 24000 | 36.310 | 34.262 | 1.060× | 4.23 | 23.96 | 1.43× |
| 24160 | 36.486 | 34.648 | 1.053× | 4.27 | 24.12 | 1.44× |
| 32000 | 47.988 | 43.766 | 1.096× | 5.65 | 31.94 | 1.37× |
| 32160 | 48.445 | 44.572 | 1.087× | 5.68 | 32.10 | 1.39× |
| 40000 | 57.460 | 53.430 | 1.075× | 7.06 | 39.93 | 1.34× |
| 40160 | 57.264 | 54.154 | 1.057× | 7.09 | 40.09 | 1.35× |
| 48000 | 68.329 | 62.127 | 1.100× | 8.47 | 47.92 | 1.30× |
| 48160 | 68.415 | 62.938 | 1.087× | 8.50 | 48.08 | 1.31× |
| 56000 | 75.956 | 71.667 | 1.060× | 9.88 | 55.90 | 1.28× |
| 56160 | 76.066 | 72.933 | 1.043× | 9.91 | 56.06 | 1.30× |
| 57440 | 77.043 | 73.934 | 1.042× | 10.14 | 57.34 | 1.29× |
| 57600 | 77.026 | 73.355 | 1.050× | 10.16 | 57.50 | 1.28× |

#### Matched runs

One binary, one warm request per arm, then BAAB ABBA. A disables
the specialization. Each arm matched all 19 files from 12ebd25f
on every request. Means in milliseconds. Positive savings indicate
faster runs. The diffusion difference is more consistent than
whole-fold wall time. Small changes in trunk or confidence time
can exceed the savings here.

| Model | Tokens | Mode | Old wall | New wall | Wall saved | Diffusion saved |
|---|---:|---|---:|---:|---:|---:|
| OB0 | 600 | 8-bit | 1709.62 | 1709.02 | 0.6 | 2.25 |
| OB0 | 800 | Approx 8-bit | 2233.04 | 2227.26 | 5.78 | 5.65 |
| OB0 | 1000 | 16-bit | 4705.07 | 4700.64 | 4.43 | 3.5 |
| OB0 | 1200 | Approx 16-bit | 6172.4 | 6166.73 | 5.66 | 6.03 |
| OB0 | 1400 | Approx 8-bit | 6064.3 | 6064.83 | -0.53 | 2.78 |
| AF3 | 800 | Approx 8-bit | 4195.52 | 4190.47 | 5.06 | 2.0 |
| AF3 | 1200 | 16-bit | 13779.42 | 13782.29 | -2.87 | 2.15 |

For AF3 16-bit at 1,200 tokens, 48,160 atom rows give a final
half tile. A separate trace confirmed 800 specialized launches per
fold. The median fell from 71.585 to 68.096 µs. Their combined
time averaged 57.25 versus 54.40 ms over two warm requests.
The full-tile-only prototype left this case unchanged.

#### OB0 seven-length sweep

H100 PCIe 350 W, CUDA 12.8. Resident PDB wall times in ms against
28175e1d. Seed 1, three recycles, 200 diffusion steps, five samples,
1,024 MSA rows. Average calls two and three. The first two sizes
stay below the grouped dispatch threshold.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 423.36 | 478.08 | 413.10 | 473.98 |
| 400 | 1643.77 | 935.03 | 1102.47 | 852.96 | 1067.06 |
| 600 | 3106.51 | 1705.09 | 1947.51 | 1432.90 | 1835.30 |
| 800 | 5164.52 | 2751.84 | 3160.45 | 2239.50 | 2918.11 |
| 1000 | 7938.60 | 4082.96 | 4694.99 | 3238.66 | 4304.75 |
| 1200 | 11492.65 | 5860.91 | 6769.71 | 4533.95 | 6169.16 |
| 1400 | 16152.59 | 8000.36 | 9362.38 | 6067.86 | 8472.42 |
| Geomean | 1.0000× | 1.8515× | 1.6053× | 2.2170× | 1.7143× |

All 532 OB0 outputs and 123 ATP control files matched 12ebd25f.
AF2, EF2 and AF3 gates and 39 unit tests passed. Seven-size
geomeans changed by +0.19%, −0.01%, −0.22% and −0.08% in
column order. Over just 600–1,400 tokens, changes were +0.26%,
+0.19%, +0.07% and −0.04%. The default modes improved on those
sizes while the approximate modes were close to flat.

#### AF3 seven-length sweep

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 532 outputs matched 12ebd25f.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 552.80 | 625.00 | 543.40 | 621.70 |
| 400 | 2683.30 | 1430.00 | 1666.60 | 1396.20 | 1651.50 |
| 600 | 5493.60 | 2868.95 | 3327.90 | 2491.45 | 3127.80 |
| 800 | 9790.20 | 4990.90 | 5810.70 | 4157.35 | 5399.55 |
| 1000 | 15623.00 | 7836.35 | 9119.40 | 6345.00 | 8294.60 |
| 1200 | 23465.00 | 11766.50 | 13703.60 | 9429.30 | 12369.95 |
| 1400 | 33648.50 | 16555.40 | 19322.60 | 12872.90 | 17402.45 |
| Geomean | 1.0000× | 1.9227× | 1.6584× | 2.2335× | 1.7690× |
| Change vs 12ebd25f | | +0.21% | +0.17% | -0.35% | -0.01% |

### Write column bias contiguously for packed grid attention

WARP suggested keeping the producer's contiguous coordinate order.
NEON tested the idea on H100 PCIe in X132. This version carries
the layout through the fused projection and gate descriptors. It
only applies when the packed FP8 K/V producer would have swapped
the bias axes for column attention. Set `AF3_DISABLE_BIAS_T=1`
to restore the old layout. The producer and consumer always agree
on the layout for each request.

The consumer swaps the query and key coordinates in the 64 × 64
TMA load. Each warp reads a transposed fragment with
`ldmatrix.x4.trans`. Advancing by 16 keys now adds 2,048 bytes
and preserves the low swizzle bits. The existing final-key mask
still operates in logical key order. No arithmetic changed.

`dev/probes/column_bias.cu` compares every output byte at 19 lengths
from 580 to 1,400 with the production strides. Padding contains
different sentinels. An intentionally mismatched layout must also
change the result. The test orders initialization and the launch
on the same stream. A previous version with separate streams
intermittently failed at 584 tokens.

At 1,400 tokens, the two 32-channel products across four heads
and 1,400 rows require 702.5 billion useful MACs per attention.
At twice the local FP16 reference rate of 371.6 trillion MACs/s
the compute-only bound is 0.945 ms. The packed column kernel took
2.955 ms in a warm OB0 trace, 3.13× that bound including softmax,
padding, the denominator and data movement.

#### Paired warm wall timings

Use the same binary in two resident workers on H100 PCIe. Warm both,
then alternate in BAABABBA order. A disables the new layout. B uses
the default layout for `--approx` in 8-bit mode. Each time is the mean
of four PDB requests in milliseconds. Use five samples, 200 diffusion
steps and 1,024 MSA rows. OB0 uses three recycles and seed 1. AF3
uses ten recycles and seed 0.

| Model | Tokens | Disabled | Enabled | Saved |
|---|---:|---:|---:|---:|
| AF3 | 800 | 4197.29 | 4179.86 | 17.44 |
| AF3 | 1400 | 12925.09 | 12879.03 | 46.05 |
| OB0 | 600 | 1424.40 | 1421.22 | 3.17 |
| OB0 | 800 | 2197.57 | 2191.33 | 6.24 |
| OB0 | 1000 | 3223.01 | 3214.06 | 8.95 |
| OB0 | 1200 | 4530.47 | 4512.78 | 17.70 |
| OB0 | 1400 | 6071.19 | 6049.64 | 21.55 |

Across the five active OB0 sizes the paired geometric mean improved
0.31%. The AF3 improvement across the two paired sizes was 0.39%.

#### OB0 seven-length sweep

Warm wall milliseconds against 28175e1d, using the mean of calls two
and three. The approximate 8-bit geometric mean slipped from 2.2363×
to 2.2288×. At 400 tokens the two calls took 845.8 and 915.1 ms
with internal times of 827.8 and 829.1 ms. The layout is inactive
at 400. Both calls remain in the reported result.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 423.31 | 477.76 | 392.92 | 470.96 |
| 400 | 1643.77 | 935.76 | 1087.24 | 880.47 | 1060.33 |
| 600 | 3106.51 | 1700.63 | 1949.04 | 1429.36 | 1830.38 |
| 800 | 5164.52 | 2747.64 | 3155.33 | 2236.39 | 2912.66 |
| 1000 | 7938.60 | 4072.01 | 4690.21 | 3222.61 | 4287.05 |
| 1200 | 11492.65 | 5854.74 | 6759.42 | 4508.27 | 6153.31 |
| 1400 | 16152.59 | 8004.18 | 9380.52 | 6041.02 | 8450.08 |
| Geomean | 1.0000× | 1.8533× | 1.6090× | 2.2288× | 1.7209× |

All 532 OB0 outputs and 123 ATP control files matched 84a807ba.
All 39 ASTRA unit tests and the AF2, EF2 and AF3 gates passed.

#### AF3 seven-length sweep

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 19 outputs matched 84a807ba.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 552.30 | 626.90 | 538.10 | 617.80 |
| 400 | 2683.30 | 1428.30 | 1666.80 | 1377.80 | 1639.70 |
| 600 | 5493.60 | 2862.25 | 3326.70 | 2471.40 | 3117.85 |
| 800 | 9790.20 | 4981.70 | 5811.70 | 4153.00 | 5376.20 |
| 1000 | 15623.00 | 7819.45 | 9114.20 | 6282.95 | 8272.35 |
| 1200 | 23465.00 | 11755.45 | 13675.45 | 9309.65 | 12342.80 |
| 1400 | 33648.50 | 16556.85 | 19301.10 | 12767.50 | 17384.10 |
| Geomean | 1.0000× | 1.9253× | 1.6586× | 2.2537× | 1.7758× |
| Change vs 84a807ba | | +0.12% | -0.00% | +0.19% | +0.42% |

### Prefetch token attention bias across query tiles

OpenBind-0 uses a shared bias tile for five samples. With two
slots the producer can stall before it issues the third query's
bias. Four slots allow the producer to start the next key tile
while consumers finish the current one. Both sides advance the
barrier phase once per four bias transfers, including blocks with
only two active queries.

* Two queries use six of the nine allocated 10 KiB query stripes.
  Releasing the last three makes room for two more 8 KiB bias tiles.
  K retains its single 128-byte swizzled load per stage.
* Three queries use all nine stripes. Reuse the Q tensor map to
  load K in three 16-channel stripes with a 32-byte swizzle.
  This removes 16 padding channels per key and frees 20 KiB across
  two K stages. Each retired K slot still fits a complete gate.
* Single queries keep two slots. Separate producer warps and
  deeper queues gave no consistent gain in the isolated tests.

This applies to the five-sample transposed-V path on the 114-SM
H100 PCIe in OpenBind-0 8-bit `--approx`. Set
`AF3_DISABLE_VT_PREFETCH=1` to restore the previous schedule.
The arithmetic and the number of steps are unchanged.

`dev/probes/vt_prefetch.cu` compares all output bytes at 17 lengths
with different sentinels. Zeroing V changed the output in every
case. The table gives median CUDA event times across four batches
of 80 launches per arm. The compute floors above include the
padded QK and PV products at 743 and 1,391 TFLOP/s.

| Tokens | Two slots (µs) | Four slots (µs) | Floor (µs) | Four slots / floor |
|---:|---:|---:|---:|---:|
| 600 | 23.32 | 22.63 | 6.53 | 3.47× |
| 800 | 38.12 | 36.81 | 12.03 | 3.06× |
| 1000 | 57.42 | 53.44 | 17.42 | 3.07× |
| 1200 | 71.66 | 67.26 | 24.61 | 2.73× |

#### Paired OpenBind-0 wall times

Two workers ran the same executable with prefetch disabled (A)
or enabled (B). After one warmup each the order was BAABABBA.
These are means in milliseconds for seed 1, three recycles,
five samples, 200 diffusion steps and 1,024 MSA rows.

| Tokens | A | B | Wall saved | Diffusion saved |
|---:|---:|---:|---:|---:|
| 600 | 1426.56 | 1424.81 | 1.76 | 2.05 |
| 800 | 2207.35 | 2199.47 | 7.88 | 7.92 |
| 1000 | 3156.74 | 3139.96 | 16.78 | 13.97 |
| 1200 | 4489.56 | 4473.98 | 15.58 | 14.02 |

The four affected lengths gained 0.34% on geometric mean. Wall
distributions overlapped at every size. Diffusion improved at
all four sizes. All 19 files matched 4dacad9b on every call.

#### OpenBind-0 seven-length sweep

Warm wall milliseconds against 28175e1d, mean of calls two and
three. Only the 8-bit approximate path at 600 through 1,200
tokens uses the new schedule in this sweep.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 421.74 | 478.03 | 394.44 | 472.68 |
| 400 | 1643.77 | 935.11 | 1088.29 | 843.85 | 1067.13 |
| 600 | 3106.51 | 1704.28 | 1949.88 | 1419.97 | 1842.42 |
| 800 | 5164.52 | 2749.32 | 3158.55 | 2220.15 | 2914.09 |
| 1000 | 7938.60 | 4080.81 | 4684.82 | 3239.25 | 4289.97 |
| 1200 | 11492.65 | 5850.74 | 6753.30 | 4498.01 | 6151.79 |
| 1400 | 16152.59 | 7985.36 | 9337.68 | 6041.74 | 8453.93 |
| Geomean | 1.0000× | 1.8539× | 1.6098× | 2.2447× | 1.7164× |

Across the four affected lengths the independent sweep gained
0.28%. The 1,000-token run took 16.6 ms longer here despite the
paired gain. The 400-token path was unchanged and recovered from
the previous slow call, contributing most of the seven-size gain.

All 532 OpenBind-0 outputs and 123 ATP control files matched
4dacad9b. The AF2, AF3 and EF2 gates and 39 unit tests passed.

#### AF3 seven-length sweep

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 19 outputs matched 4dacad9b.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 552.90 | 623.90 | 537.30 | 620.50 |
| 400 | 2683.30 | 1428.40 | 1668.10 | 1374.50 | 1650.60 |
| 600 | 5493.60 | 2864.25 | 3327.25 | 2450.60 | 3126.35 |
| 800 | 9790.20 | 4986.05 | 5816.35 | 4104.95 | 5391.40 |
| 1000 | 15623.00 | 7821.65 | 9119.40 | 6288.20 | 8278.60 |
| 1200 | 23465.00 | 11747.70 | 13676.40 | 9320.65 | 12356.75 |
| 1400 | 33648.50 | 16534.15 | 19300.40 | 12799.70 | 17383.95 |
| Geomean | 1.0000× | 1.9250× | 1.6592× | 2.2600× | 1.7711× |
| Change vs 4dacad9b | | -0.01% | +0.03% | +0.28% | -0.26% |

### Reuse packed FP8 grid attention bias across row pairs

WARP's q209 experiment suggested keeping some bias fragments in
registers. In our paired schedule a warpgroup issues QK for two
rows, accumulates both PV products and then repeats with the next
two rows. The four rows have the same bias. Keep the first one or
two 16-key fragments across the first pair and reload the rest.
Each fragment occupies four 32-bit words per thread. The normal
orientation uses XOR to advance across the swizzle. The transposed
orientation advances by 2,048 bytes.

Use this on packed 8-bit `--approx` grids with more than 14 query
tiles. Split grids and final key widths rounded to 64 keep eight
words. Other grids keep four. At 1,200 tokens four gave more
consistent timing, while eight did better at 1,000 and 1,400.
The last key tile keeps its existing mask and reload. Items with
three queries keep their original schedule. Set
`AF3_DISABLE_BIAS_HOLD=1` for the previous schedule.

In three isolated trials on this H100 PCIe, keeping all 16 words
spilled to an 88-byte stack frame and cut throughput by about 30%.
Combining PV and the next QK into a single WGMMA group also lost
time here. Separate trials of a balanced peak reduction, duplicate
bias loads, earlier reloads, head grouping and L2 hints did not
produce a consistent gain across the five sizes from 600 to 1,400.

Use `dev/probes/column_bias.cu` with `--hold` to check 206 lengths
from 580 to 1,400 in steps of four, both bias orientations and
both denominator scales. The first column after length in timing
lines selects transposed bias, followed by OB0 scale, reuse,
round and microseconds per launch. Use the median of rounds 4–23
with five calls per round. Compute floors use four heads and 32
QK and 40 PV channels at 1,391 TFLOP/s. They exclude softmax,
padding, memory traffic and synchronization.

Both runs matched all 824 comparisons. All 19 layout controls
passed. Below are medians pooled over the two runs, summing
row and column times for each length and scale.

| Model | Tokens | Before (µs) | After (µs) | Speedup | Floor (µs) | After / floor |
|---|---:|---:|---:|---:|---:|---:|
| AF3 | 1000 | 2241.04 | 2216.45 | 1.0111× | 828.18 | 2.68× |
| AF3 | 1200 | 3805.62 | 3803.96 | 1.0004× | 1431.10 | 2.66× |
| AF3 | 1400 | 5919.80 | 5845.36 | 1.0127× | 2272.53 | 2.57× |
| OB0 | 1000 | 2244.71 | 2222.63 | 1.0099× | 828.18 | 2.68× |
| OB0 | 1200 | 3702.79 | 3688.28 | 1.0039× | 1431.10 | 2.58× |
| OB0 | 1400 | 5888.94 | 5814.94 | 1.0127× | 2272.53 | 2.56× |

#### Paired warm wall times

Two workers served the same binary on the 350 W H100 PCIe.
A disabled reuse and B enabled it. Both used 1,024 MSA rows,
five samples, 200 steps and 8-bit `--approx`. OpenBind-0 used
seed 1 and three recycles. AF3 used seed 0 and ten recycles.
Each worker warmed once. The first series used BAABABBA.
OpenBind-0 repeated the lengths in reverse order with two
ABBABAAB sequences. The table pools all timed calls. Positive
savings mean faster calls. All times are milliseconds.

| Model | Tokens | Calls per arm | A | B | Wall saved | Trunk saved | Internal total saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| OB0 | 1000 | 12 | 3210.34 | 3203.04 | 7.30 | 5.17 | 6.87 |
| OB0 | 1200 | 12 | 4507.50 | 4497.69 | 9.81 | 4.04 | 5.83 |
| OB0 | 1400 | 12 | 6015.87 | 5995.67 | 20.20 | 13.19 | 10.63 |
| AF3 | 1000 | 4 | 6363.38 | 6350.21 | 13.17 | 17.32 | 13.52 |
| AF3 | 1400 | 4 | 12887.11 | 12852.77 | 34.34 | 36.67 | 34.52 |

Across these paired lengths the wall geometric mean improved
0.26% on OB0 and 0.24% on AF3. On OB0 at 1,400 the first run
saved 30.78 ms wall but only 1.60 ms internally. The longer
repeat saved 14.91 ms wall and 15.14 ms internally. All timed
AF3 calls with reuse were faster than all controls at each length.

#### OpenBind-0 seven-length sweep

Warm wall milliseconds against 28175e1d, mean of calls two and
three. The 8-bit approximate path gained 0.32% across the three
affected lengths and 0.14% over all seven. At 1,400 the independent
sweep took 4.07 ms longer despite the gain in paired runs.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 421.98 | 482.00 | 394.71 | 472.65 |
| 400 | 1643.77 | 937.87 | 1087.30 | 843.65 | 1066.79 |
| 600 | 3106.51 | 1705.05 | 1950.86 | 1418.77 | 1835.60 |
| 800 | 5164.52 | 2750.75 | 3157.29 | 2220.82 | 2910.75 |
| 1000 | 7938.60 | 4074.96 | 4689.17 | 3208.55 | 4297.88 |
| 1200 | 11492.65 | 5846.15 | 6759.22 | 4494.65 | 6150.03 |
| 1400 | 16152.59 | 7985.31 | 9384.07 | 6045.80 | 8445.15 |
| Geomean | 1.0000× | 1.8533× | 1.6066× | 2.2478× | 1.7176× |

All 532 OB0 outputs and 123 ATP control files matched 09afc6f5.
The AF2, AF3 and EF2 gates and 39 unit tests passed. All 80
production variants of `streamRows8_4x4K` used 96 registers
and zero stack or local memory.

#### AF3 seven-length sweep

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 19 outputs matched 09afc6f5.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 553.50 | 624.30 | 537.20 | 622.40 |
| 400 | 2683.30 | 1429.90 | 1668.30 | 1374.80 | 1652.00 |
| 600 | 5493.60 | 2869.95 | 3327.15 | 2452.85 | 3125.85 |
| 800 | 9790.20 | 4988.15 | 5808.60 | 4112.10 | 5389.60 |
| 1000 | 15623.00 | 7816.65 | 9100.35 | 6275.00 | 8278.60 |
| 1200 | 23465.00 | 11740.90 | 13682.40 | 9318.70 | 12350.20 |
| 1400 | 33648.50 | 16526.30 | 19301.30 | 12761.95 | 17375.75 |
| Geomean | 1.0000× | 1.9242× | 1.6597× | 2.2608× | 1.7705× |
| Change vs 09afc6f5 | | -0.04% | +0.03% | +0.04% | -0.03% |

### Pack FP8 keys with FP16 values for grid attention

NEON X133 suggested packing keys and values together even when
their element widths differ. This version keeps the existing
weight packing, normalization, FP8 Q/K and FP16 V calculations.
On the 114-SM H100 the default 8-bit path uses this layout for
full four-head grids with 580–1,400 tokens divisible by four.
Set `AF3_DISABLE_KV816=1` before launch to run the strided control.
The 16-bit and approximate paths retain their existing layouts.

Reserve 128 bytes per pair for Q at the start of the existing
1,024-byte-per-pair allocation. Group the remainder by four rows,
64 keys and one head. Each 24 KiB group starts with four 2 KiB
key tiles with 32-byte swizzling, then four 4 KiB value tiles
with 64-byte swizzling. Each producer writes one row across four
heads with one TMA store for K and one for V. Attention reads
the whole group with one raw TMA load. For column attention the
projection can write contiguous bias and the reader transposes
the bias in shared memory.

#### Isolated checks

Run `bash dev/probes/toutgin90.sh --mixed-row` and repeat with
`--mixed-column`, then with `PROBE_SWAP=1` for the other column
orientation. The probes unpack the three projections and compare
their bits along with the pair update and bias. All 24 cases
matched, including partial tiles at 580, 644 and 1,348 tokens.

Compile `dev/probes/mixed_grid.cu` with the command in its header.
It compares attention with strided data, packed data and packed
data with transposed bias. All 206 supported sizes matched in
both orientations. Timing rows report tokens, layout (0, 1, 2),
round and microseconds per call. The starting layout rotates.
Take the median of rounds 2–17, four launches per round.

Compute floors use 1,391 TFLOP/s for FP8 and 743 TFLOP/s for
FP16 on this card. Count four heads with 32 FP8 QK and 40 FP16
PV channels. Each projection kernel performs five 128×128
products and one 128×8 product per pair in FP16. These floors
exclude padding, memory traffic, softmax and synchronization.

| Kernel | Tokens | Before (µs) | After (µs) | Floor (µs) | After / floor |
|---|---:|---:|---:|---:|---:|
| Row projection | 600 | 305.97 | 303.26 | 80.38 | 3.77× |
| Row attention | 600 | 482.76 | 475.08 | 132.78 | 3.58× |
| Column projection | 600 | 323.78 | 321.26 | 80.38 | 4.00× |
| Column attention | 600 | 482.76 | 474.62 | 132.78 | 3.57× |
| Row projection | 800 | 532.84 | 525.99 | 142.89 | 3.68× |
| Row attention | 800 | 1000.77 | 996.39 | 314.74 | 3.17× |
| Column projection | 800 | 555.06 | 541.35 | 142.89 | 3.79× |
| Column attention | 800 | 1000.77 | 995.19 | 314.74 | 3.16× |
| Row projection | 1000 | 954.49 | 924.39 | 223.27 | 4.14× |
| Row attention | 1000 | 1834.91 | 1831.74 | 614.73 | 2.98× |
| Column projection | 1000 | 908.02 | 866.86 | 223.27 | 3.88× |
| Column attention | 1000 | 1834.91 | 1826.22 | 614.73 | 2.97× |
| Row projection | 1200 | 1259.88 | 1239.10 | 321.51 | 3.85× |
| Row attention | 1200 | 3136.31 | 3143.70 | 1062.25 | 2.96× |
| Column projection | 1200 | 1249.38 | 1180.71 | 321.51 | 3.67× |
| Column attention | 1200 | 3136.31 | 3138.12 | 1062.25 | 2.95× |
| Row projection | 1400 | 1780.60 | 1725.99 | 437.60 | 3.94× |
| Row attention | 1400 | 5089.63 | 4988.47 | 1686.81 | 2.96× |
| Column projection | 1400 | 1726.63 | 1650.43 | 437.60 | 3.77× |
| Column attention | 1400 | 5089.63 | 5132.51 | 1686.81 | 3.04× |

#### Paired warm wall times

Two resident workers served the same binary on the 350 W H100
PCIe. Each warmed once. Timed calls alternated in BAABABBA
order with A using the old layout and B using the packed layout.
Each call used five samples, 200 steps, 1,024 MSA rows and
default 8-bit math. AF3 used seed 0 and ten recycles. OpenBind-0
used seed 1 and three recycles. The table shows arithmetic means
in milliseconds. Positive savings mean faster calls.

| Model | Tokens | Strided | Packed | Wall saved | Trunk saved | Total saved |
|---|---:|---:|---:|---:|---:|---:|
| AF3 | 800 | 5038.96 | 4980.01 | 58.95 | 54.28 | 58.77 |
| AF3 | 1400 | 16575.26 | 16370.42 | 204.84 | 199.00 | 204.98 |
| OB0 | 600 | 1703.80 | 1694.87 | 8.93 | 7.60 | 8.65 |
| OB0 | 800 | 2734.81 | 2711.44 | 23.37 | 20.85 | 22.97 |
| OB0 | 1000 | 4071.76 | 4035.27 | 36.49 | 29.15 | 30.10 |
| OB0 | 1200 | 5833.21 | 5780.40 | 52.82 | 46.80 | 54.73 |
| OB0 | 1400 | 7978.57 | 7906.58 | 71.99 | 66.15 | 71.88 |

Across the paired lengths the geometric mean speedup was
1.22% for AF3 and 0.82% for OB0. All 19 outputs of each call matched
4bda8b1f.

#### OpenBind-0 seven-length sweep

Warm wall milliseconds against 28175e1d, mean of calls two and
three. The 8-bit default geometric mean improved 0.97%. The
unchanged 200 and 400 cases also ran faster, so use the paired
measurements above to estimate the benefit of the layout.
The unchanged 8-bit approximate path measured 0.33% slower.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 417.10 | 476.02 | 397.65 | 472.54 |
| 400 | 1643.77 | 926.30 | 1085.65 | 852.02 | 1065.22 |
| 600 | 3106.51 | 1697.21 | 1945.36 | 1428.51 | 1836.06 |
| 800 | 5164.52 | 2724.88 | 3155.85 | 2224.35 | 2912.94 |
| 1000 | 7938.60 | 4035.11 | 4686.50 | 3204.73 | 4291.46 |
| 1200 | 11492.65 | 5787.82 | 6756.98 | 4499.82 | 6154.70 |
| 1400 | 16152.59 | 7907.15 | 9337.57 | 6030.91 | 8447.26 |
| Geomean | 1.0000× | 1.8714× | 1.6119× | 2.2403× | 1.7179× |

#### AF3 seven-length sweep using internal fold time

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 19 outputs matched 4bda8b1f.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 553.40 | 623.50 | 537.50 | 621.10 |
| 400 | 2683.30 | 1428.10 | 1667.50 | 1377.70 | 1649.70 |
| 600 | 5493.60 | 2840.60 | 3327.40 | 2472.80 | 3125.70 |
| 800 | 9790.20 | 4916.95 | 5807.05 | 4126.65 | 5391.55 |
| 1000 | 15623.00 | 7735.45 | 9094.95 | 6269.10 | 8266.40 |
| 1200 | 23465.00 | 11602.65 | 13686.95 | 9306.10 | 12339.60 |
| 1400 | 33648.50 | 16352.20 | 19314.10 | 12733.85 | 17389.25 |
| Geomean | 1.0000× | 1.9405× | 1.6601× | 2.2577× | 1.7717× |
| Change vs 4bda8b1f | | +0.85% | +0.02% | -0.14% | +0.07% |

### Combine FP8 value stores in the diffusion projection

This is the five-sample OpenBind-0 protein path on the 114-SM H100
with 8-bit `--approx`. The normalized activations and weights have
independent row and channel scales. Keep FP32 accumulation and
scaling, FP16 queries, keys and gates, and transposed FP8 values.
The first block still uses the original projection. Set
`AF3_DISABLE_VT_WIDE=1` before launch to run the previous schedule.

NEON X134 packs adjacent eight-row groups within a 16-key segment.
Each lane can store the two FP8 pairs as one 32-bit word. Every
warp then writes all 128 bytes of its segment in one instruction.
The output allocation and token attention reader stay the same.

Each CTA covers 144 rows. WARP pointed out that when the number of
tokens is a multiple of 16, all groups can pair even in tiles that
span samples. Check each segment against the last live row. For
lengths congruent to eight modulo 16, peel the first and last groups
when the tile starts halfway through a segment. Use the original
16-bit stores in tiles that cross a sample boundary at these lengths.
A version that restarted pairing at each boundary cost more time at
1,400 tokens. The producer also prefetches both TMA descriptors, and
consumers issue the scale loads after the first WGMMA group.

#### Isolated checks

Compile the projection probe and compare both variants with cuBLAS.
The scales are powers of two varying across rows and channels.
The test decodes each transposed value and checks untouched padding
and guard bytes. It uses 24 input and weight buffers, five graph
launches per round and the median of rounds 3–17. The table shows
microseconds per projection. The compute floor counts two operations
per multiply-add on the padded rows at 1,391 TFLOP/s.

```bash
nvcc -arch=sm_90a -O1 -std=c++17 --use_fast_math --split-compile 16 \
  -DPROBE_QKV144 -DPROBE_MIX144 dev/probes/dgemm90.cu -lcuda -lcublas -o /tmp/dg
for n in 176 184 192 200 376 384 392 400 584 592 600 784 792 800 \
         984 992 1000 1008 1184 1192 1200 1208 1384 1392 1400
do
  rows=$(( (5*n+15)/16*16 ))
  PROBE_SCALED_VT=1 PROBE_VT_TOKENS=$n AF3_DISABLE_VT_WIDE=1 /tmp/dg "$rows" 3072 768
  PROBE_SCALED_VT=1 PROBE_VT_TOKENS=$n /tmp/dg "$rows" 3072 768
done
```

All 50 checks matched. The seven-length projection geometric mean
improved 3.98%. Both variants used 128 registers per thread with
no stack or local memory.

| Tokens | Original (µs) | New (µs) | Speedup | Tensor floor (µs) | New / floor |
|---|---:|---:|---:|---:|---:|
| 200 | 8.65 | 8.57 | 1.009× | 3.42 | 2.51× |
| 400 | 14.01 | 12.69 | 1.104× | 6.78 | 1.87× |
| 600 | 21.31 | 20.76 | 1.026× | 10.20 | 2.04× |
| 800 | 27.50 | 26.37 | 1.043× | 13.57 | 1.94× |
| 1000 | 35.91 | 35.40 | 1.014× | 16.99 | 2.08× |
| 1200 | 43.10 | 41.13 | 1.048× | 20.35 | 2.02× |
| 1400 | 49.43 | 47.69 | 1.036× | 23.77 | 2.01× |

#### OpenBind-0 paired comparisons

Two resident workers ran the same binary on the 350 W H100 PCIe.
A used the old schedule and B the new one. After one warmup each,
the first series used ABBABAAB. The second reversed the length
order and ran BAABABBA twice. The table pools 12 calls per arm.
All requests used seed 1, three recycles, 200 steps, five samples,
1,024 MSA rows and 8-bit `--approx`. Times are arithmetic means
in milliseconds. Positive savings mean faster calls.

| Tokens | Old wall | New wall | Wall saved | Diffusion saved | Internal total saved |
|---|---:|---:|---:|---:|---:|
| 200 | 397.98 | 398.09 | -0.11 | -0.36 | -0.10 |
| 400 | 850.52 | 852.50 | -1.99 | 1.63 | 1.50 |
| 600 | 1431.69 | 1426.98 | 4.71 | 0.06 | 4.11 |
| 800 | 2228.59 | 2222.41 | 6.18 | 6.69 | 6.50 |
| 1000 | 3207.83 | 3205.08 | 2.75 | 2.22 | 3.13 |
| 1200 | 4493.69 | 4491.74 | 1.95 | 8.00 | 3.80 |
| 1400 | 6025.29 | 6016.17 | 9.12 | 11.63 | 8.18 |

Wall geometric mean gain using means 0.089%, medians 0.148%.

The paired wall gains were small relative to variation in the
unaffected stages. At 400 tokens the diffusion and internal timers
improved, but average wall time increased. At 200 tokens both
internal and wall times rose by about 0.1 ms.

#### OpenBind-0 seven-length sweep

Warm wall milliseconds against 28175e1d, mean of calls two and
three. The 8-bit approximate path gained 0.15% over dd4bc1ea,
including 8.2 ms less diffusion time at 1,400 tokens. The unchanged
8-bit default path measured 0.52% slower. All 532 OB0 output files
and all 123 ATP control files matched dd4bc1ea.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 421.10 | 477.94 | 396.38 | 473.72 |
| 400 | 1643.77 | 935.86 | 1107.61 | 842.12 | 1065.03 |
| 600 | 3106.51 | 1709.66 | 1951.77 | 1439.62 | 1836.67 |
| 800 | 5164.52 | 2729.77 | 3155.48 | 2224.64 | 2913.27 |
| 1000 | 7938.60 | 4048.62 | 4685.13 | 3206.26 | 4292.87 |
| 1200 | 11492.65 | 5799.67 | 6752.61 | 4490.33 | 6152.72 |
| 1400 | 16152.59 | 7924.03 | 9342.47 | 6018.89 | 8468.16 |
| Geomean | 1.0000× | 1.8617× | 1.6057× | 2.2437× | 1.7166× |

#### AF3 control sweep using internal fold time

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
All 19 outputs matched dd4bc1ea.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 552.70 | 624.30 | 539.20 | 622.40 |
| 400 | 2683.30 | 1429.50 | 1667.50 | 1379.10 | 1653.10 |
| 600 | 5493.60 | 2843.15 | 3327.25 | 2462.50 | 3131.45 |
| 800 | 9790.20 | 4927.10 | 5805.45 | 4133.25 | 5392.20 |
| 1000 | 15623.00 | 7739.55 | 9096.85 | 6277.80 | 8287.15 |
| 1200 | 23465.00 | 11589.90 | 13697.05 | 9318.65 | 12343.30 |
| 1400 | 33648.50 | 16337.95 | 19310.45 | 12748.90 | 17363.15 |
| Geomean | 1.0000× | 1.9401× | 1.6597× | 2.2559× | 1.7698× |
| Change vs dd4bc1ea | | -0.02% | -0.02% | -0.08% | -0.11% |

### Reuse the updated pair for column LayerNorm

In the fused row output and column input kernel, each four-lane
group already has two full BF16 rows after the residual update.
The old path reloaded them from shared memory to reduce each row
with 16 lanes. The new one keeps both rows in registers and uses
the same two-pass FP32 reduction as the first LayerNorm. It also
moves the gathered input and residual in groups of four matrices
with `ldmatrix` and `stmatrix`. These transfers alone gave 0.999×
on the packed path and 1.006× with folded weights in an early probe.

The reduction order changes, so this applies only to 8-bit
`--approx` on 114-SM Hopper with packed column K/V and transposed
values. The default, 16-bit and ligand paths keep the old reduction.
Set `AF3_DISABLE_GG_QUAD=1` to restore it for a paired comparison.

#### Isolated kernel

Run `bash dev/probes/toutgin90.sh --bridge-quad` with the GPU
idle. The two arms use identical value scaling. The probe checks
the entire updated pair byte for byte and reports changes in the
projected QKV and bias. The synthetic timing is the median of the
last 20 of 80 alternating rounds, eight launches per arm per round.
Geometric mean speedups were 1.085× with the AF3 layout and 1.036×
with the folded OB0 layout. Both variants had zero stack and local
bytes in the full binary. The new paths used 254 and 247 registers
per thread respectively.

The cold HBM estimate counts 512 bytes read per pair position
(pair and gathered input), 392 bytes written (pair, Q and four
bias values) and 256 bytes written per padded position for K/V.
It uses 1,949 GB/s reads and 1,986 GB/s writes and assumes cached
weights. At 1,400 tokens, the five padded 128-by-128 projections
and the 128-by-8 bias product take at least 440 µs at 743 TFLOP/s.
The HBM estimate is larger. Cache hits can reduce the traffic.

| Tokens | AF3 old → new (µs) | OB0 old → new (µs) | HBM estimate (µs) | New / estimate AF3, OB0 |
|---:|---:|---:|---:|---:|
| 600 | 311.14 → 294.44 | 294.81 → 289.23 | 215.1 | 1.37×, 1.34× |
| 800 | 537.13 → 500.27 | 493.64 → 484.51 | 380.2 | 1.32×, 1.27× |
| 1000 | 894.01 → 809.02 | 811.16 → 767.18 | 592.1 | 1.37×, 1.30× |
| 1200 | 1182.07 → 1087.54 | 1126.48 → 1071.03 | 850.6 | 1.28×, 1.26× |
| 1400 | 1653.14 → 1501.10 | 1490.97 → 1444.78 | 1155.9 | 1.30×, 1.25× |

#### Paired timing

Two servers used the same executable with the switch disabled
and enabled. After one warmup each, four timed requests per
server ran in ABBA BAAB order. AF3 uses the internal fold timer
and OpenBind-0 uses client wall time. Positive savings favor
the new kernel. The other two sweep lengths bypass it.

| Tokens | AF3 old → new (ms) | AF3 trunk saved (ms) | OB0 old → new (ms) | OB0 trunk saved (ms) |
|---:|---:|---:|---:|---:|
| 600 | 2476.00 → 2467.65 | 8.00 | 1426.68 → 1423.57 | 2.23 |
| 800 | 4130.60 → 4111.80 | 18.62 | 2220.63 → 2213.98 | 4.02 |
| 1000 | 6285.50 → 6250.82 | 33.00 | 3204.50 → 3195.21 | 6.73 |
| 1200 | 9337.27 → 9281.88 | 52.30 | 4486.67 → 4488.73 | 10.03 |
| 1400 | 12735.27 → 12683.98 | 50.07 | 5965.57 → 5952.72 | 8.28 |

#### Confidence changes

Each value is the mean paired change ± standard error across
seeds 1–8 after averaging five samples per seed. The pLDDT
column averages the chain means. Confidence is a proxy for
accuracy. Seed variation can mask a small systematic change.

| Model | Tokens | Δ pLDDT | Δ pTM | Δ ipTM |
|---|---:|---:|---:|---:|
| OB0 | 800 | +0.010 ± 0.101 | +0.00192 ± 0.00190 | +0.00248 ± 0.00280 |
| AF3 | 800 | -0.195 ± 0.354 | +0.00094 ± 0.00474 | +0.00166 ± 0.00596 |
| OB0 | 1400 | +0.031 ± 0.052 | +0.00070 ± 0.00062 | +0.00080 ± 0.00071 |

Across the five affected lengths, paired fold speed improved 0.47%
for AF3 and 0.20% for OB0. A separate seven-length sweep versus
f3dc6231 improved 0.29% and 0.39% respectively in 8-bit
`--approx`. The two unaffected short lengths also contribute
timing noise in the latter comparison. At 1,200 tokens, the OB0
trunk saved 10.03 ms in the paired run, while diffusion took
14.00 ms longer. The net wall time increased 2.07 ms.

All 19 output files matched f3dc6231 in each of the 23 unaffected
cases per model. The two benchmarked lengths below 577 use the
previous schedule. At the five longer lengths in 8-bit `--approx`,
the new results repeated within each arm and differed between arms.
The eight-seed ATP check matched all 123 files. AF2, AF3 and EF2
gates and 39 unit tests passed.

#### OpenBind-0 against 28175e1d

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 1, three recycles, 200 diffusion steps, five samples, 1,024
MSA rows. Mean of two warm client wall times.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 420.99 | 478.09 | 394.30 | 471.01 |
| 400 | 1643.77 | 932.76 | 1085.70 | 843.18 | 1065.42 |
| 600 | 3106.51 | 1694.20 | 1946.31 | 1421.76 | 1833.51 |
| 800 | 5164.52 | 2721.31 | 3150.28 | 2216.61 | 2912.57 |
| 1000 | 7938.60 | 4046.50 | 4678.98 | 3197.31 | 4282.61 |
| 1200 | 11492.65 | 5810.56 | 6746.40 | 4470.26 | 6145.09 |
| 1400 | 16152.59 | 7911.25 | 9334.37 | 6018.76 | 8445.63 |
| Geomean | 1.0000× | 1.8659× | 1.6120× | 2.2525× | 1.7200× |

#### AF3 against 28175e1d

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
The new schedule is limited to 8-bit approximate grids above 576 tokens.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 551.50 | 623.60 | 539.00 | 624.30 |
| 400 | 2683.30 | 1426.80 | 1667.80 | 1380.70 | 1648.30 |
| 600 | 5493.60 | 2840.55 | 3323.70 | 2462.35 | 3127.05 |
| 800 | 9790.20 | 4920.10 | 5804.50 | 4107.55 | 5392.75 |
| 1000 | 15623.00 | 7739.05 | 9081.75 | 6253.35 | 8269.70 |
| 1200 | 23465.00 | 11583.00 | 13668.80 | 9266.55 | 12338.85 |
| 1400 | 33648.50 | 16315.80 | 19290.25 | 12680.25 | 17372.00 |
| Geomean | 1.0000× | 1.9425× | 1.6613× | 2.2625× | 1.7706× |
| Change vs f3dc6231 | | +0.12% | +0.10% | +0.29% | +0.04% |

### Halve the row attention output traffic before the column projection

Adapted WARP's 5f6a1bae for the 114-SM H100 PCIe. The row kernel
rounds each normalized FP16 output to E4M3 before it reaches the
gate. One XOR shuffle pairs adjacent lanes so each 32-bit word
holds channels 0, 1, 8 and 9 or their counterparts. The column
projection reads one 8 KiB tile with TMA and unpacks pairs to
FP16 in registers. This saves 128 bytes each way per pair
position. Specializing the writer at compile time avoided a
1–3% penalty measured on the original writer with a runtime branch.

Only 8-bit `--approx` uses this on full packed row grids with
transposed V and lengths divisible by four from 580 to 1,400.
Set `AF3_DISABLE_GATHER8=1` to restore the previous FP16 handoff.
The existing FP16 overflow check precedes the store. Finite values
outside the E4M3 range can saturate at ±448.

#### Isolated kernels

Build `dev/probes/gather8.cu` with the command in its header and
run the binary. All 206 eligible lengths matched independently
rounded output byte for byte and left the guard region intact.
Run `PROBE_GATHER8=1 bash dev/probes/toutgin90.sh --bridge-quad 580 600 644 768 800 984 1000 1024 1200 1280 1348 1400`.
Both layouts matched the pair, QKV and bias bytes exactly at
all 12 lengths when given the same rounded values.

Writer times are medians of the final 12 of 16 rounds with four
launches per arm. Reader times use the final 20 of 80 rounds with
eight launches per arm. The writer floor counts the two live
attention products at 1,407 TFLOP/s. The cold reader estimate
counts 384 bytes read and 392 written per position plus 256 bytes
written per padded K/V position, at 1,949 GB/s read and 1,986 GB/s
write. Ratios divide new time by the respective estimate.

| Tokens | Writer (µs) | AF3 reader (µs) | OB0 reader (µs) | Writer ratio | Reader ratios AF3, OB0 |
|---:|---:|---:|---:|---:|---:|
| 600 | 236.7 → 226.8 | 291.9 → 282.6 | 286.9 → 262.8 | 2.89× | 1.48×, 1.37× |
| 800 | 543.7 → 535.5 | 495.2 → 481.9 | 481.8 → 442.5 | 2.87× | 1.42×, 1.31× |
| 1000 | 994.6 → 981.6 | 796.8 → 829.0 | 754.1 → 698.2 | 2.70× | 1.57×, 1.33× |
| 1200 | 1814.7 → 1810.4 | 1075.7 → 1052.6 | 1061.5 → 999.5 | 2.88× | 1.39×, 1.32× |
| 1400 | 2699.1 → 2683.3 | 1468.3 → 1426.0 | 1434.3 → 1314.6 | 2.69× | 1.39×, 1.28× |

#### Paired timing

Two servers used the same executable with the switch disabled
and enabled. After one warmup each, four timed requests per
server ran in ABBA BAAB order. AF3 uses the internal fold timer
and OpenBind-0 uses client wall time. Positive savings favor
the new kernel. The other two sweep lengths bypass it.

| Tokens | AF3 old → new (ms) | AF3 trunk saved (ms) | OB0 old → new (ms) | OB0 trunk saved (ms) |
|---:|---:|---:|---:|---:|
| 600 | 2466.62 → 2458.05 | 7.67 | 1423.24 → 1417.85 | 4.35 |
| 800 | 4116.18 → 4091.50 | 25.25 | 2234.46 → 2204.10 | 9.15 |
| 1000 | 6259.93 → 6225.62 | 34.15 | 3203.46 → 3183.67 | 15.48 |
| 1200 | 9283.65 → 9243.98 | 40.60 | 4478.72 → 4459.27 | 15.83 |
| 1400 | 12694.92 → 12644.70 | 39.50 | 5942.12 → 5901.23 | 34.73 |

#### Confidence changes

Each value is the mean paired change ± standard error across
seeds 1–8 after averaging five samples per seed. The pLDDT
column averages the chain means. Confidence is a proxy for
accuracy. Seed variation can mask a small systematic change.

| Model | Tokens | Δ pLDDT | Δ pTM | Δ ipTM |
|---|---:|---:|---:|---:|
| OB0 | 800 | -0.021 ± 0.089 | +0.00032 ± 0.00192 | -0.00056 ± 0.00268 |
| AF3 | 800 | +0.193 ± 0.226 | +0.00109 ± 0.00487 | +0.00114 ± 0.00657 |
| OB0 | 1400 | +0.011 ± 0.068 | +0.00004 ± 0.00076 | -0.00001 ± 0.00090 |
| AF3 | 1400 | +0.142 ± 0.149 | +0.00007 ± 0.00109 | +0.00002 ± 0.00121 |

Across the five affected lengths, the paired geometric mean
improved 0.47% for AF3 and 0.70% for OB0. A slow baseline request
at 800 inflated the OB0 gain. Using medians gives 0.60%. In the
separate seven-length sweep against f3454033, 8-bit `--approx`
improved 0.28% for AF3 and 0.36% for OB0. Both comparisons found
a gain at each affected length on both models.

For AF3 at 800, seed 0 lost 1.13 mean chain pLDDT. The additional
eight seeds averaged +0.193 with standard error 0.226. The seed
checks ran in blocks, so their times include drift. For example,
the 800-token OB0 block took 42 ms longer with the new path
while alternating arms saved 30 ms on average.

The five affected cases per model produced different outputs
between arms and repeated exactly within each arm. All 19 files
matched f3454033 in each of the 23 other cases per model. The ATP
check matched all 123 files. AF2, AF3 and EF2 gates passed along
with 39 unit tests.

#### OpenBind-0 against 28175e1d

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 1, three recycles, 200 diffusion steps, five samples, 1,024
MSA rows. Mean of two warm client wall times.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 422.06 | 476.97 | 393.21 | 474.69 |
| 400 | 1643.77 | 936.15 | 1086.52 | 842.94 | 1065.52 |
| 600 | 3106.51 | 1696.06 | 1946.61 | 1419.16 | 1837.35 |
| 800 | 5164.52 | 2725.33 | 3153.63 | 2209.05 | 2915.70 |
| 1000 | 7938.60 | 4048.51 | 4680.27 | 3182.63 | 4293.88 |
| 1200 | 11492.65 | 5789.82 | 6747.93 | 4454.23 | 6149.29 |
| 1400 | 16152.59 | 7906.76 | 9343.85 | 5967.52 | 8442.11 |
| Geomean | 1.0000× | 1.8646× | 1.6117× | 2.2606× | 1.7165× |

#### AF3 against 28175e1d

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
The new schedule is limited to 8-bit approximate grids above 576 tokens.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 551.80 | 623.90 | 539.10 | 619.80 |
| 400 | 2683.30 | 1425.80 | 1665.70 | 1380.80 | 1650.50 |
| 600 | 5493.60 | 2841.10 | 3325.85 | 2453.20 | 3126.55 |
| 800 | 9790.20 | 4923.90 | 5813.40 | 4088.85 | 5388.45 |
| 1000 | 15623.00 | 7733.80 | 9097.40 | 6221.10 | 8274.20 |
| 1200 | 23465.00 | 11600.90 | 13701.85 | 9236.95 | 12321.10 |
| 1400 | 33648.50 | 16315.30 | 19295.85 | 12641.45 | 17350.90 |
| Geomean | 1.0000× | 1.9420× | 1.6600× | 2.2688× | 1.7729× |
| Change vs f3454033 | | -0.02% | -0.08% | +0.28% | +0.13% |

### Share diffusion normalization across three samples and two samples

Each feed-forward input has five samples with identical gate,
scale and shift arrays. The preceding output projection supplies
different updates to each sample. A 96-thread block now reuses
the conditioning and its FP32 sigmoid results over samples 0–2.
A second block covers samples 3–4. Each sample still uses the
same FP32 reduction tree, stores its own BF16 residual and feeds
the up projection with E4M3 at scale 16. In the full build this
used 64 registers per thread with no stack or local memory.

The first block of the model reads FP32 residuals and stays on
the old path. The new schedule requires five samples, compact
retained residuals, strides divisible by eight and a 114-SM
Hopper at 576–1,400 tokens in 8-bit `--approx`. Set
`AF3_DISABLE_NORM3=1` to restore one block per sample.

#### Cold buffers and graph replay

Run `bash dev/probes/sample_norm.sh --three` with the GPU idle.
The probe compares every BF16 residual and E4M3 output byte
after each of 24 updates at eight lengths. All matched,
including at 640 and 641 where the reference kernel changes.
The table reports median CUDA event times over 15 rounds of 48
calls cycling through eight buffers. The cold HBM estimate
counts 19,968 bytes read per token (five states, five updates
and one copy of each conditioning array) and 11,520 written
(five states and five outputs) at 1,949 and 1,986 GB/s.

The isolated test with cold buffers slowed slightly. A synthetic
graph alternating the normalization, up and down projections
over 24 sets of weights improved by 1.5–3.7% across 600–1,400
tokens. The same test lost 0.3% at 400. Actual folds also
include attention, different projection schedules and overlapping
launches. Adding raw kernel durations double counts overlaps.

| Tokens | Cold old → new (µs) | HBM estimate (µs) | New / estimate |
|---:|---:|---:|---:|
| 600 | 14.259 → 14.653 | 9.63 | 1.52× |
| 800 | 17.917 → 17.981 | 12.84 | 1.40× |
| 1000 | 21.425 → 21.597 | 16.05 | 1.35× |
| 1200 | 25.255 → 25.434 | 19.26 | 1.32× |
| 1400 | 28.833 → 29.020 | 22.46 | 1.29× |

#### Paired timing

Two resident workers ran the same executable with grouping
disabled and enabled. After one warmup, each arm ran four
times in ABBA BAAB order. OpenBind-0 also ran a reversed
BAAB ABBA series. Times below are means of the four AF3 fold
times or eight OB0 client wall times per arm. Positive savings
favor the grouped kernel.

| Tokens | AF3 old → new (ms) | AF3 diffusion saved (ms) | OB0 old → new (ms) | OB0 diffusion saved (ms) |
|---:|---:|---:|---:|---:|
| 600 | 2455.03 → 2451.62 | 2.15 | 1416.03 → 1414.49 | 2.10 |
| 800 | 4093.03 → 4089.30 | 1.50 | 2204.89 → 2210.33 | 3.04 |
| 1000 | 6222.00 → 6213.05 | 5.72 | 3177.89 → 3174.57 | 3.38 |
| 1200 | 9244.15 → 9225.60 | 5.50 | 4456.51 → 4452.44 | 7.57 |
| 1400 | 12623.10 → 12613.73 | 8.38 | 5927.03 → 5910.11 | 12.09 |

Across these five lengths, geometric means improved by 0.13%
for AF3 and 0.07% for OB0. Using medians gives 0.16% and 0.14%.
At 800 tokens one OB0 request took 2,262 ms, so the mean wall
time rose despite a shorter diffusion stage. In the independent
seven-length sweep against bff17605, 8-bit `--approx` improved
by 0.26% for AF3 and 0.11% for OB0. All five affected lengths
improved on both models in that sweep. Changes of this size also
include timing noise in unrelated stages.

All 1,064 output files matched bff17605 across the 56 cases.
The eight-seed ATP check matched all 123 files. AF2, AF3 and
EF2 gates and 39 unit tests passed.

#### OpenBind-0 against 28175e1d

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 1, three recycles, 200 diffusion steps, five samples, 1,024
MSA rows. Mean of two warm client wall times.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 422.33 | 475.71 | 394.63 | 472.90 |
| 400 | 1643.77 | 936.48 | 1087.55 | 845.43 | 1066.18 |
| 600 | 3106.51 | 1694.77 | 1948.74 | 1412.52 | 1834.09 |
| 800 | 5164.52 | 2721.43 | 3151.37 | 2204.17 | 2918.19 |
| 1000 | 7938.60 | 4040.94 | 4681.53 | 3173.59 | 4289.05 |
| 1200 | 11492.65 | 5812.17 | 6759.34 | 4441.72 | 6146.49 |
| 1400 | 16152.59 | 7911.19 | 9328.61 | 5956.50 | 8444.24 |
| Geomean | 1.0000× | 1.8642× | 1.6119× | 2.2632× | 1.7179× |

#### AF3 against 28175e1d

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
The new schedule is limited to 8-bit approximate grids from 576 through 1400 tokens.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 552.90 | 623.50 | 537.40 | 621.50 |
| 400 | 2683.30 | 1427.80 | 1667.70 | 1380.60 | 1649.70 |
| 600 | 5493.60 | 2839.40 | 3356.60 | 2438.25 | 3125.30 |
| 800 | 9790.20 | 4921.70 | 5814.70 | 4084.00 | 5390.10 |
| 1000 | 15623.00 | 7735.75 | 9101.30 | 6203.85 | 8276.15 |
| 1200 | 23465.00 | 11587.70 | 13684.40 | 9209.65 | 12344.75 |
| 1400 | 33648.50 | 16341.20 | 19310.50 | 12620.95 | 17388.70 |
| Geomean | 1.0000× | 1.9412× | 1.6576× | 2.2746× | 1.7713× |
| Change vs bff17605 | | -0.04% | -0.14% | +0.26% | -0.09% |

### Signed INT8 projection in OpenBind-0 diffusion

WARP's signed Q/K results suggested testing all four panels of
the scaled QKVG projection with signed operands. Keep one scale
per activation row and one per weight output channel. Map the
largest absolute value to 127, rounding to nearest even. In the
normalization kernel, adding 1.5 × 2²³ after a separately rounded
multiply puts the integer in the low byte. Combine four bytes
with three permutations. The largest possible dot product is
768 × 127² = 12,387,072, exactly representable in FP32. Convert
the S32 accumulator once, then apply both inverse scales.

This changes numerical results. Only the OpenBind-0 five-sample
compact residual path in 8-bit `--approx` on 114-SM Hopper uses
it. The first transformer block, short monomers and all AF3
requests keep their existing projections. Cache signed and E4M3
weights separately so one server can switch input sizes. Q, K
and gate outputs stay FP16. V uses the same FP16 or transposed
E4M3 layout as before. Set `AF3_DISABLE_INT8_QKV=1` for the
previous scaled E4M3 path. `AF3_DISABLE_SCALED_QKV=1` selects
the mixed control with FP16 Q/K products on the tested long inputs.

#### Kernel checks and timing

Compile `dev/probes/signed_qkvg.cu` with the command in its header.
All 20 lengths from 384 to 1,400 passed both V layouts, including
the padding and guard regions. The probe checks the packed signed
weights, inverse channel scales and output bytes against a cuBLAS
S32 reference. The full signed projection used 128 registers and
the input normalization used 32, both without local memory.

At 1,400 tokens, 49 × 144 padded rows by 3,072 outputs with
768 input channels give a nominal tensor floor of 23.94 µs at
1,391 TOP/s, assuming the measured FP8 rate for INT8. The cold
HBM estimate is 22.94 µs at 1,949 GB/s reads and 1,986 GB/s writes.
A standalone signed projection with transposed V took 45.72 µs
(1.91× the tensor estimate) versus 46.84 µs for E4M3. Across
400–1,400 by 200, the isolated gain was only 0.17%.

On an initial build with direct integer conversions, measure from
the previous down projection's completion through normalization,
QKVG, attention and the output projection. Averaging the medians
of two traces per arm in ABBA order, each with 9,200 windows,
gave 94.72 → 94.18 µs at 800 and 196.85 → 195.81 µs at 1,400.
The final packed conversion matched the direct conversion on
synthetic inputs. Two resident workers using the two conversions
matched all 19 files per request when alternating 200, 400 and
800 in different orders.

#### Confidence

Each entry is the paired mean change from scaled E4M3 to INT8
± standard error over seeds 1–8 after averaging five samples per
seed. pLDDT averages chain means. The last column divides the
pTM change by the change from E4M3 to the mixed FP16 Q/K control.
The signed projection moves pTM toward that control on all four
inputs, while pLDDT drops on three. These are confidence metrics
and do not establish structural accuracy.

| Input | Tokens | Δ pLDDT | Δ pTM | Δ ipTM | pTM gap recovered |
|---|---:|---:|---:|---:|---:|
| Single chain | 800 | +0.108 ± 0.009 | +0.00295 ± 0.00033 | — | 57% |
| Single chain | 1400 | -0.179 ± 0.037 | +0.00173 ± 0.00051 | — | 52% |
| Repeated chain | 800 | -0.180 ± 0.097 | +0.00463 ± 0.00222 | +0.00682 ± 0.00324 | 54% |
| Repeated chain | 1400 | -0.186 ± 0.092 | +0.00299 ± 0.00065 | +0.00361 ± 0.00080 | 73% |

#### Paired timing

Two resident workers served the same requests, one with the
previous FP8 projection and one with INT8. After warming each
worker once, the order was BAAB ABBA. Positive savings favor INT8.

| Tokens | FP8 wall (ms) | INT8 wall (ms) | Diffusion saved (ms) | Wall saved (ms) |
|---:|---:|---:|---:|---:|
| 200 | 398.43 | 397.87 | 0.70 | 0.56 |
| 400 | 849.56 | 844.02 | 4.40 | 5.54 |
| 600 | 1428.39 | 1408.63 | 2.82 | 19.75 |
| 800 | 2206.74 | 2196.45 | 8.55 | 10.29 |
| 1000 | 3182.85 | 3169.18 | 12.05 | 13.67 |
| 1200 | 4451.73 | 4432.23 | 16.35 | 19.51 |
| 1400 | 5960.00 | 5940.07 | 18.85 | 19.93 |

Across the six affected lengths, the paired wall geometric mean
improved 0.62%. A slow baseline request at 600 tokens inflated
the gain. Using medians gives 0.49%. The 200-token control keeps
the previous path in both arms. The independent seven-length
8-bit `--approx` sweep versus 488794f3 improved OB0 wall time by
0.29% and diffusion by 0.73%. At 1,400 tokens, diffusion saved
13.60 ms but wall time increased by 2.43 ms. AF3 measured 0.23%
slower in this mode despite bypassing the signed path.

All 950 output files from the 50 unaffected cases matched
488794f3. The six changed cases repeated within each arm.
All 32 signed seed means matched the direct integer conversion
for each confidence metric reported above. The eight-seed ATP
check matched all 123 files. AF2, AF3 and EF2 gates passed along
with 39 unit tests.

#### OpenBind-0 against 28175e1d

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 1, three recycles, 200 diffusion steps, five samples, 1,024
MSA rows. Mean of two warm client wall times.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 421.38 | 478.22 | 392.37 | 472.39 |
| 400 | 1643.77 | 936.58 | 1084.74 | 839.43 | 1065.38 |
| 600 | 3106.51 | 1695.10 | 1947.04 | 1408.86 | 1835.14 |
| 800 | 5164.52 | 2727.53 | 3159.11 | 2199.03 | 2919.22 |
| 1000 | 7938.60 | 4046.57 | 4685.26 | 3172.13 | 4303.00 |
| 1200 | 11492.65 | 5806.24 | 6788.21 | 4429.99 | 6165.21 |
| 1400 | 16152.59 | 7935.09 | 9349.54 | 5958.93 | 8467.37 |
| Geomean | 1.0000× | 1.8632× | 1.6093× | 2.2698× | 1.7159× |

#### AF3 against 28175e1d

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
AF3 keeps its previous projection.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 552.70 | 624.00 | 536.60 | 621.90 |
| 400 | 2683.30 | 1428.20 | 1666.10 | 1384.60 | 1648.10 |
| 600 | 5493.60 | 2837.20 | 3327.60 | 2450.70 | 3128.35 |
| 800 | 9790.20 | 4924.80 | 5838.30 | 4094.05 | 5401.25 |
| 1000 | 15623.00 | 7747.80 | 9115.30 | 6221.15 | 8289.85 |
| 1200 | 23465.00 | 11610.30 | 13705.05 | 9229.05 | 12363.90 |
| 1400 | 33648.50 | 16353.00 | 19341.55 | 12646.20 | 17408.25 |
| Geomean | 1.0000× | 1.9401× | 1.6576× | 2.2695× | 1.7695× |
| Change vs 488794f3 | | -0.06% | +0.00% | -0.23% | -0.10% |

### OpenBind-0 signed QKVG scales and nonfinite values

WARP spotted that a floating maximum starting at zero can
discard even a whole row of NaNs. An INT8 output cannot carry
a NaN on its own. For signed activation rows and weight columns,
take the unsigned maximum of absolute FP32 bits. Infinity and NaN
sort above every finite value. Propagate either through a quiet
NaN inverse scale so dequantization preserves the failure. The
E4M3 path keeps its previous reduction.

The shared warp reduction uses REDUX on SM80 and newer. A
96-thread block merges the three warp maxima for one activation
row. The signed QKVG probe tests isolated bad values, a NaN row,
zero and finite extrema for both operand scales. The integer GEMM
and both V layouts passed the cuBLAS comparison at 20 lengths.
An extracted compactNorm8K at 1,000 tokens matched cc3e2334 on
5,000 finite rows including scale bytes. Injecting one NaN, one
positive infinity, one negative infinity and a full row of NaNs
in the affine shifts gave 20 NaN scales across five samples.
The other 4,980 rows stayed byte-exact.

Isolated signed normalization took 40 registers versus 32 with no
spills. Alternate 200-launch batches, 60 timing pairs per length
after warmup, running lengths in both directions. The geometric
mean of paired speedups was 1.064×. The table shows medians in µs.

| Tokens | cc3e2334 | Unsigned reduction |
|---:|---:|---:|
| 400 | 6.32 | 5.71 |
| 600 | 7.75 | 7.12 |
| 800 | 8.84 | 8.29 |
| 1000 | 10.27 | 9.71 |
| 1200 | 12.09 | 11.62 |
| 1400 | 15.36 | 14.99 |

At 1,000 tokens, five samples each read five 16-bit inputs
and write a BF16 state, signed bytes and one FP32 scale per row.
That is 49.94 MB of logical traffic. At 74 GB/s per SM across
114 SMs the L2 transfer floor is 5.92 µs, so the warmed writer
takes 1.64× this estimate. Reuse of common gate, scale and shift
across samples can lower physical traffic.

The full 8-bit approximate OB0 fold showed little change. After
one warm call per binary, BAABABBA wall time gave 1.00066× across
seven lengths. All paired outputs matched. The signed writer fix
is for correctness.

#### One-wave token attention experiment

WARP suggested adapting the six-consumer schedule from 8ae0702f
to 114 SMs. For 16 query tiles each head takes seven blocks.
Each handles a pair of queries across all five samples. The spare
warpgroup divides queries 14 and 15 across blocks in groups of
2, 2, 1 and 2, 1, 1, 1 samples. This covers 1,280 tiles with 112
blocks. The three bias streams and the gate loads fit without spills.

At 1,000 tokens, reusing the existing dual accumulator arithmetic
matched the two-wave dual kernel exactly and took 68.30 versus
98.92 µs. Production runSix took 67.40 µs. Combining the shift
with the exponential bias and increasing the peak threshold to
four gave paired ratios of 1.022, 1.019, 1.025, 0.997 and 0.956×
at 968, 984, 1,000, 1,008 and 1,024 tokens. Using a 56-column
tensor product to accumulate the denominator gave 1.013, 1.009,
1.015, 0.990 and 0.952×. The first variant also differed from
the dual kernel by up to 0.21 in synthetic tests with V in ±8 and
wide scores. Neither schedule is enabled.

#### OpenBind-0 against 28175e1d

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 1, three recycles, 200 diffusion steps, five samples, 1,024
MSA rows. Mean of two warm client wall times.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 422.47 | 479.08 | 392.38 | 503.76 |
| 400 | 1643.77 | 933.47 | 1102.65 | 839.01 | 1063.82 |
| 600 | 3106.51 | 1695.61 | 1949.53 | 1411.50 | 1834.75 |
| 800 | 5164.52 | 2725.36 | 3159.36 | 2196.12 | 2918.65 |
| 1000 | 7938.60 | 4046.74 | 4692.83 | 3169.50 | 4320.78 |
| 1200 | 11492.65 | 5797.32 | 6759.28 | 4430.51 | 6143.77 |
| 1400 | 16152.59 | 7917.48 | 9340.10 | 5948.50 | 8454.25 |
| Geomean | 1.0000× | 1.8646× | 1.6056× | 2.2706× | 1.7009× |

All 1,064 model outputs and 123 ATP files matched cc3e2334.
The AF2, AF3 and EF2 gates and 39 unit tests passed. The 16-bit
approximate sweep includes a 534.8 ms request at 200 tokens.
A separate paired repeat at that length gave 464.72 ms before
and 464.57 ms after. The table retains the original sweep.

#### AF3 against 28175e1d

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
AF3 keeps its previous projection.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 552.00 | 625.70 | 538.20 | 621.60 |
| 400 | 2683.30 | 1429.50 | 1665.90 | 1376.60 | 1649.40 |
| 600 | 5493.60 | 2843.55 | 3326.80 | 2449.95 | 3160.40 |
| 800 | 9790.20 | 4928.00 | 5805.25 | 4091.15 | 5394.55 |
| 1000 | 15623.00 | 7738.90 | 9108.00 | 6223.25 | 8279.15 |
| 1200 | 23465.00 | 11611.45 | 13679.60 | 9236.65 | 12337.00 |
| 1400 | 33648.50 | 16328.30 | 19299.15 | 12637.95 | 17357.70 |
| Geomean | 1.0000× | 1.9401× | 1.6596× | 2.2706× | 1.7688× |
| Change vs cc3e2334 | | +0.00% | +0.12% | +0.05% | -0.04% |

The timing sweeps used prepared inputs and cpp 8ee1833. During
validation the upstream featurizer advanced to 918da94. After
updating the pin, we rebuilt all three ports. All 1,761 executable
GPU sections in the AF3 binary matched. The embedded CUDA data
differed only in three occurrences of an internal symbol identifier.
All three gates passed again, as did 40 featurizer tests. Repeating
the ATP audit and the 400 and 1,000 token approximate OB0 checks
in both precisions reproduced all 123 and 76 files respectively.

### Rotate diffusion QKVG panels across seven row tiles

On H100 PCIe, 112 persistent blocks cover seven 144-row tiles
and all sixteen 192-column panels. Each block advances by 112.
For logical tile b, wave g = floor(b / 112), use row tile
7g + b mod 7 and column panel (floor(b / 7) + 4g) mod 16.
Within a wave, seven adjacent blocks share a weight panel.
For every row, adding 4g permutes the sixteen columns. Every
output therefore has one writer. The first weight prefetch,
the TMA producer and the consumers use the same mapping.

The signed OpenBind-0 kernel previously visited all row tiles
before advancing a column. Each wave now shares just seven
activation tiles. Rotation distributes the four panels that
directly write transposed V among different blocks. Use this
for complete groups starting at 21 row tiles, with the original
schedule for the shorter two-wave case. On the shared FP16
projection, the old order already covered seven row tiles per
wave. Grouping by weight improves locality without changing
the activation footprint. Leave partial waves alone. Set
`AF3_DISABLE_QKV_ROTATE=1` before launch to restore both controls.
Kernel attributes are initialized separately for each schedule.

#### Kernel tests

Compare 24 paired timing batches per length in alternating order.
Each batch replays eight graphs of 24 projections, rotating
activation and weight buffers. The signed projection matched
the cuBLAS integer reference for all 17 eligible multiples of
eight from 584 to 1,400 tokens, with a 1.0533× geometric mean
and a range of 1.0267–1.0978×. The signed regression probe
checks both output layouts on 29 distinct lengths and repeats
400 at the end. Both enabled and disabled runs passed. The
half projection matched cuBLAS at 15 padded row counts including
a partial wave. Both kernels used 128 registers with no spills.

| Tokens | Signed µs before → after | FP16 µs before → after |
|---:|---:|---:|
| 400 | unchanged | 25.12 → 24.76 |
| 600 | 21.12 → 20.44 | 37.51 → 36.30 |
| 800 | 27.37 → 26.05 | unchanged |
| 1000 | 38.16 → 34.99 | 63.69 → 60.48 |
| 1200 | 44.53 → 41.56 | 74.44 → 71.74 |
| 1400 | 51.50 → 49.11 | 86.64 → 84.08 |

At 1,400 tokens, 49 × 144 padded rows by 3,072 columns by 768
input channels give a nominal INT8 floor of 23.94 µs at 1,391
TOP/s, assuming the measured FP8 rate. The cold memory estimate
is 22.94 µs. The signed result is 2.05× the compute floor. The
FP16 probe estimates 44.49 µs for 7,008 rows at 743 TFLOP/s
and 29.62 µs for cold transfers, putting 84.08 µs at 1.89×
the compute estimate.

Increasing the signed tile height to 192 drops one wave at
800–1,400. It leaves space for three pipeline stages. Delaying
some scale loads eliminated the register spills but still lost
7–14% at these lengths. The 144-row schedule keeps four stages.
A separate experiment using NEON's per-sample V boundaries at
984–1,008 gained another 0.5–2.3% in isolation. That change
remains experimental.

#### Production overlap and paired folds

On OB0 at 1,000 tokens, measure four warm CUPTI traces in ABBA
order with programmatic dependent launch enabled. Average the
two medians per arm. Each signed trace contains 9,200 projection
windows and each FP16 trace contains 9,600. The full window spans
the preceding down projection's completion through normalization,
QKVG, token attention and the output projection.

| Mode | QKVG µs before → after | Full window µs before → after |
|---|---:|---:|
| OB0 8-bit approximate | 38.096 → 36.512 | 129.490 → 126.258 |
| OB0 16-bit default | 62.633 → 62.289 | 184.883 → 184.531 |

Use the same combined binary in both workers. Warm each once,
then alternate ABBABAAB for signed and AF3, BAABABBA for OB0
FP16. At the five tested lengths per mode, the geometric mean
of ratios of mean times improved 0.20% for OB0 approximate
8-bit wall, 0.07% for OB0 default 16-bit wall and 0.05% for
AF3 default 16-bit total. The latter two are close to timing
noise. Median-based gains were 0.29%, 0.01% and 0.06%.

At 1,000 tokens, the combined change saved 11.75 ms of OB0
approximate 8-bit diffusion and 12.03 ms of wall time. At 800,
diffusion improved 5.88 ms while mean wall time increased
4.36 ms, including one 2,243.8 ms request. A separate build
with only the signed change improved wall time by 0.18% over
the five affected lengths. The independent seven-length OB0
approximate 8-bit sweep improved 0.24%. The 16-bit approximate
geometric mean includes recovery from a slow 200-token control
request in 65f258cd, outside the new schedule. AF3 default
16-bit measured 0.03% slower in the independent sweep.

All 1,064 model output files matched 65f258cd. The eight-seed
ATP check matched all 123 files. AF2, AF3 and EF2 gates and
39 unit tests passed.

#### OpenBind-0 against 28175e1d

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 1, three recycles, 200 diffusion steps, five samples, 1,024
MSA rows. Mean of two warm client wall times.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 425.30 | 475.89 | 393.56 | 473.77 |
| 400 | 1643.77 | 936.02 | 1085.91 | 834.75 | 1064.22 |
| 600 | 3106.51 | 1694.22 | 1945.02 | 1407.70 | 1832.94 |
| 800 | 5164.52 | 2725.25 | 3152.40 | 2192.57 | 2916.08 |
| 1000 | 7938.60 | 4040.07 | 4683.21 | 3153.26 | 4282.37 |
| 1200 | 11492.65 | 5796.76 | 6749.65 | 4421.58 | 6144.11 |
| 1400 | 16152.59 | 7923.83 | 9342.85 | 5928.14 | 8442.29 |
| Geomean | 1.0000× | 1.8625× | 1.6125× | 2.2761× | 1.7187× |

#### AF3 against 28175e1d

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
The half projection uses the same scheduling change.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 551.60 | 626.20 | 541.70 | 619.70 |
| 400 | 2683.30 | 1427.80 | 1665.40 | 1379.60 | 1649.00 |
| 600 | 5493.60 | 2837.95 | 3328.25 | 2452.65 | 3127.30 |
| 800 | 9790.20 | 4925.05 | 5816.55 | 4088.35 | 5392.85 |
| 1000 | 15623.00 | 7739.80 | 9102.55 | 6217.00 | 8265.25 |
| 1200 | 23465.00 | 11592.45 | 13679.80 | 9220.40 | 12336.55 |
| 1400 | 33648.50 | 16320.45 | 19293.10 | 12612.50 | 17388.45 |
| Geomean | 1.0000× | 1.9419× | 1.6591× | 2.2692× | 1.7723× |
| Change vs 65f258cd | | +0.09% | -0.03% | -0.06% | +0.20% |

The timing sweeps used prepared inputs and cpp 918da94. After
updating the native client to 5a877db, we rebuilt the three
ports and reran their gates. All 1,763 GPU executable sections
in the AF3 binary matched. The standalone CIF test and 40
featurizer tests passed. Repeating the ATP audit and four
approximate OB0 cases at 400 and 1,000 tokens in both precisions
reproduced all 123 and 76 files respectively.

### Use eight rows for the final two FP8 queries

WARP's C176 paired tail can also use the existing packed FP8
four-query loop. For 4m + 2 query tiles the previous schedule
used m − 1 quads and two triples per group of four rows. For eight
rows, issue 2m quads then one pair. This saves one work item
and two bias loads per key tile per eight rows and head.
The number of packed KV loads stays the same.
Every query still sees the same sequence of key tiles.

Each of the three stages takes 52 KiB. Reserve 32 KiB of bias,
2 KiB for the second denominator, then 16 KiB for KV and 2 KiB
for its denominator. On a paired item only two bias tiles are
needed. The second KV fits into the remaining 16 KiB of bias
space. Both denominators stay initialized across the whole loop.
Each stage transfers 48 KiB in either case. Two Q slots plus
barriers bring the allocation to 227,408 bytes. Warpgroups 2
and 3 consume the same two bias tiles as groups 0 and 1 while
reading and writing four rows farther down.

Use this on the 114-SM H100 PCIe for packed approximate 8-bit
attention at 14, 18 and 22 query tiles with rows divisible by
eight. The other shapes keep the previous schedule. The switch
`AF3_DISABLE_PAIRED_KV=1` restores it everywhere. The ten-tile
probe gained only 0.47% at 600 tokens. A separate mixed triple
and pair schedule was flat at 800 tokens and generally slower
at 17 tiles, with gains at 21 tiles. It remains experimental.

#### Attention kernel measurements

Run `dev/probes/column_bias.cu` with `--paired`. Both orientations
and both denominator scales matched byte for byte at 46 lengths,
including 23 four-row fallbacks. All 16 paired specializations
compiled without spills. Time 24 alternating batches of five
launches per arm. Combine the two orientation medians for each
ratio. Across the 23 eligible lengths the geometric mean was
1.0307× at AF3 scale and 1.0301× at OpenBind-0 scale. The smallest
gains were 1.64% and 1.86% respectively.

The table reports mean time across orientations in microseconds.
The compute floor at 1,391 TFLOP/s counts four heads, 32 channels
for QK and 40 for PV, with query rows padded to 64 and key
columns to 16 for QK and 32 for PV.

| Tokens | Scale | Control | Paired | Speedup | Floor | Paired / floor |
|---:|---|---:|---:|---:|---:|---:|
| 864 | AF3 | 772.20 | 740.96 | 1.0422× | 276.97 | 2.68× |
| 1120 | AF3 | 1562.25 | 1532.78 | 1.0192× | 598.39 | 2.56× |
| 1400 | AF3 | 2980.33 | 2913.43 | 1.0230× | 1149.29 | 2.54× |
| 864 | OB0 | 765.53 | 734.44 | 1.0423× | 276.97 | 2.65× |
| 1120 | OB0 | 1561.92 | 1531.39 | 1.0199× | 598.39 | 2.56× |
| 1400 | OB0 | 2981.05 | 2912.33 | 1.0236× | 1149.29 | 2.53× |

#### Paired full folds

Use the same binary with one warmed worker per schedule. Alternate
ABBABAAB and compare means, with A the control. All 19 outputs
matched at each length. At 1,120 tokens, slower diffusion offset most
of the trunk gain. At 1,400 the separate seven-length sweep also
saved 17.21 ms of OB0 wall time and 54.10 ms of AF3 total time.

| Model | Tokens | Metric | Control ms | Paired ms | Trunk saved ms | Speedup |
|---|---:|---|---:|---:|---:|---:|
| OB0 | 864 | Wall | 2665.14 | 2653.73 | 11.97 | 1.0043× |
| OB0 | 1120 | Wall | 4242.15 | 4241.65 | 7.32 | 1.0001× |
| OB0 | 1400 | Wall | 5850.36 | 5819.58 | 23.25 | 1.0053× |
| AF3 | 1400 | Total | 12623.32 | 12572.50 | 44.10 | 1.0040× |

Only 1,400 in the standard sweep uses the new path. Changes in the
other six timings measure run variation. The two off-grid cases
use six 144-token chains and seven 160-token chains respectively.

#### OpenBind-0 against 28175e1d

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 1, three recycles, 200 diffusion steps, five samples, 1,024
MSA rows. Mean of two warm client wall times.

| Tokens | Main | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 682.40 | 421.26 | 476.98 | 395.24 | 473.15 |
| 400 | 1643.77 | 933.54 | 1085.87 | 838.66 | 1064.33 |
| 600 | 3106.51 | 1693.75 | 1946.10 | 1403.30 | 1835.14 |
| 800 | 5164.52 | 2725.39 | 3148.88 | 2187.80 | 2913.87 |
| 1000 | 7938.60 | 4043.27 | 4686.84 | 3151.29 | 4284.84 |
| 1200 | 11492.65 | 5793.06 | 6756.32 | 4412.88 | 6142.39 |
| 1400 | 16152.59 | 7921.62 | 9340.76 | 5910.93 | 8433.90 |
| Geomean | 1.0000× | 1.8659× | 1.6117× | 2.2767× | 1.7191× |

#### AF3 against 28175e1d

H100 PCIe 350 W, CUDA 12.8. Resident PDB requests in milliseconds,
seed 0, 10 recycles, 200 diffusion steps, five samples, 1,024 MSA
rows. Median of five warm calls at 200 and 400 and two elsewhere.
The paired schedule applies to approximate 8-bit at 1,400 tokens.

| Tokens | 28175e1d | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---:|---:|---:|---:|---:|---:|
| 200 | 942.80 | 554.00 | 624.70 | 538.70 | 620.70 |
| 400 | 2683.30 | 1426.80 | 1667.60 | 1379.50 | 1647.50 |
| 600 | 5493.60 | 2837.95 | 3329.15 | 2438.15 | 3122.75 |
| 800 | 9790.20 | 4922.45 | 5803.30 | 4078.90 | 5387.85 |
| 1000 | 15623.00 | 7736.10 | 9098.65 | 6196.00 | 8276.55 |
| 1200 | 23465.00 | 11596.20 | 13678.60 | 9209.50 | 12333.25 |
| 1400 | 33648.50 | 16351.90 | 19291.00 | 12558.40 | 17382.35 |
| Geomean | 1.0000× | 1.9405× | 1.6600× | 2.2765× | 1.7726× |
| Change vs 6c4b20bc | | -0.07% | +0.05% | +0.33% | +0.01% |

Across the seven lengths, two models and four modes all 1,064
files matched 6c4b20bc. The eight-seed ATP audit reproduced all
123 files. All three ports passed their gates and 39 unit tests
passed. The OB0 default 8-bit result crosses a rounding boundary
from 1.8625× to 1.8659×. That path does not use this change.

### Short final chunks in AF3 and OpenBind-0 grid attention

With the standard Hopper row cap, a grid of 1,272 tokens splits into
412 + 412 + 412 + 36 rows. The short final chunk used to prevent
fusion for the whole grid. Following OPUS 83265dd7, allow the full
projection when it fits the scratch budget. This can change the Q/K
format on those last rows, so require `--approx`. The mask, bias and
memory checks remain in force. Limit the change to unmodified protein
jobs on the 114-SM H100 through 1,400 tokens. Set
`AF3_DISABLE_JOIN_TAIL=1` to restore the previous check.

At the standard cap and minimum tile size the affected intervals
are 725–756, 1,025–1,055 and 1,255–1,285. None of the seven regular
benchmark lengths triggers this optimization.

#### Whole-fold timing

The inputs use successive copies of 5CAJ chain A, with a separate
chain ID per copy and the last copy cropped to length. Alignments
use 1,024 rows. The table shows the average internal fold time in
milliseconds on calls two and three, with seed 1, ten recycles,
200 steps, five samples and CIF output. Both candidate modes use
`--approx`. Original and joined use the same test binary with the
environment switch above. The release binary reproduced all 152
joined output files. This is a separate protocol from the OpenBind-0
seven-length wall times used in commit titles.

| Model | Tokens | Stock 28175e1d | Original 8-bit | Joined 8-bit | Original 16-bit | Joined 16-bit |
|---|---:|---:|---:|---:|---:|---:|
| OB0 | 736 | 8110.15 | 4598.45 | 3533.60 | 5477.25 | 4599.20 |
| OB0 | 1033 | 17263.60 | 9883.25 | 7355.45 | 11117.45 | 9257.30 |
| OB0 | 1272 | 26782.00 | 14892.90 | 10192.05 | 17980.55 | 14001.95 |
| AF3 | 736 | 8230.25 | 4647.85 | 3572.55 | 5501.80 | 4624.20 |

On the single-chain 1,272-token OB0 trace, the joined FP8 grid
used 592 calls per orientation of `streamRows8_4x4K`. They averaged
2.23 and 2.20 ms. The QK and PV tensor floor is 0.863 ms per
orientation at 1,391 TFLOP/s with 1,280 padded queries and keys,
four heads and 32 + 40 channels. These calls cost 2.59× and
2.55× that floor including softmax and data movement.

#### Accuracy checks

Match seed, sample, chain ID, residue number and residue identity.
Independently align each chain's Cα coordinates. At 1,272 tokens the
median difference from stock over 25 chain fits was 0.59 Å in 8-bit
and 0.22 Å in 16-bit. On residues with stock Cα pLDDT at least 70,
the respective medians were 0.21 and 0.15 Å.

At 736 tokens, five OB0 seeds with five samples each gave 75 matched
8-bit chain fits. Median, 90th percentile and maximum differences
were 0.38, 3.22 and 12.69 Å. Comparing stock across different seeds
gave 1.17, 11.59 and 24.22 Å. The same comparisons restricted to
stock Cα pLDDT at least 70 gave 0.18, 0.29 and 7.90 Å versus
0.26, 7.32 and 23.91 Å. These synthetic inputs do not establish
interface accuracy.

The separate tiled 1,272-token input has one continuous chain.
Joining changed mean pTM from 0.389 for stock to 0.586 across five
seeds. Whole-chain median RMSD was 34.18 Å versus 28.22 Å between
stock seeds. Fitting the four complete 261-residue repeats separately
gave 0.45 Å versus 0.55 Å. The final 228 residues gave 0.51 Å
versus 0.61 Å. Preserve the global and confidence diagnostics
alongside the local fits.

### One FP16 grid launch per orientation at 1,345–1,400 tokens

The 114-SM H100 PCIe now groups the four heads of a row group
together. Rechecking the earlier 360-row override with this schedule
showed a benefit from removing it. At 1,400 tokens the old launches
covered 360 + 360 + 360 + 320 rows. The new launch covers all
1,400. This only changes the scaled FP16 grid path. It leaves the
projection admission check for short final chunks unchanged.

On this 350 W card with CUDA 12.8, the grid microbenchmark matched
output bytes for every length in 1,345–1,400 at both denominator
scales, plus packed K/V for multiples of four. Of the 140 shape,
layout and scale combinations, 22 were timed at six lengths.
The full grid was 1.016–1.038× faster with geometric mean 1.026×.
Pairing the two final queries across eight rows helped at 864 and
1,120 in isolation but lost at 600. At 1,400 the existing kernel
on the full grid beat the paired variants tested.

At 1,400 tokens with `--approx --no-fp8`, five samples and 200
steps, a test binary switched the row limit at runtime. Warm
ABBA-BAAB comparisons matched all 19 files per request against
d7bd9604. AF3 with ten recycles averaged 17,377.98 → 17,336.68 ms
internal fold time. OpenBind-0 with three recycles averaged
8,331.65 → 8,311.58 ms wall time, with drift across the run.

For a separate profiled ten-recycle OpenBind-0 ABBA comparison,
CUPTI counted 4,736 → 1,184 launches of `streamRows16_4x4K`.
Their combined time fell from 5,448.48 to 5,386.33 ms. The two
orientations averaged 4.55 ms per full launch. The QK and PV
compute floor at 743 TFLOP/s is 2.15 ms for four heads, 1,400
rows, 1,408 padded query and key positions and 32 + 40 channels.
The measured time was 2.11× this floor. Total fold time fell
from 17,543.85 to 17,500.25 ms. Another ten-recycle test at 1,368
tokens averaged 17,053.63 → 17,001.85 ms over four alternating
groups of three calls, excluding the first call of each group.

### Fuse consecutive triangle updates in 16-bit approximate inference

Adapted NEON df360f2c's two-warpgroup schedule for the 114-SM H100
PCIe. The 200–1,400 token path requires an eligible protein job with
an all-ones mask, 128 channels, BF16 pair storage and FP16 projections.
Use `--approx --no-fp8` to exercise it and `AF3_DISABLE_TT16=1` for
the previous path. The default and 8-bit paths retain their math.

Exchange the operands of the outgoing contraction so the product
arrives in incoming order. Each warpgroup applies the outgoing gate
and rounds the updated pair to BF16 once. The same bits feed both the
residual store and incoming LayerNorm. FP16 accumulators hold the two
outgoing products and four incoming products. Keep the two outgoing
weight matrices resident and stream incoming weights through two
32 KiB buffers. At 1,400 tokens, avoiding the second pair load saves
501.76 MB of logical reads per call.

The last one to sixteen rows use four columns per tile. Preserve
the actual row pitch even when it exceeds the contraction dimension.
Each plane zeros the inner reduction padding for real rows. Its TMA
map clips the outer dimension to the live width. WARP suggested
poisoning these regions separately. Across 18 lengths including 1,025
and 1,031 (reduction width 1,040, stride 1,088), NaNs in the reduction
padding before the producer, outer padding or stride gap yielded
identical live BF16 cuBLAS products and subsequent gated residuals
to zero-filled buffers.

Isolated CUDA events in µs, 12 paired batches of ten launches per
arm. The control includes both kernels. The transposed product is
supplied to the fused kernel. Full folds include the contraction.
The cold HBM estimate counts 512 bytes read and 768 written per live
position at 1,949 and 1,986 GB/s. The tensor estimate counts six
128-wide projections per issued position at 743 TFLOP/s. The TMA
estimate includes the pair and product, one 128 KiB incoming weight
stream per 128 positions and 64 KiB of resident weights per block
at 78 GB/s per SM. All exceed a 2.07 µs launch for these sizes.

| Tokens | Separate | Fused | Tensor | TMA reads | Cold HBM | Fused / HBM |
|---:|---:|---:|---:|---:|---:|---:|
| 200 | 47.46 | 35.45 | 11.01 | 8.03 | 25.98 | 1.36× |
| 400 | 170.83 | 135.8 | 42.34 | 28.48 | 103.90 | 1.31× |
| 600 | 370.13 | 299.21 | 101.61 | 67.17 | 233.79 | 1.28× |
| 800 | 663.8 | 538.79 | 176.13 | 115.82 | 415.62 | 1.30× |
| 1000 | 1015.43 | 857.13 | 270.96 | 177.73 | 649.41 | 1.32× |
| 1200 | 1445.45 | 1220.54 | 386.12 | 252.90 | 935.14 | 1.31× |
| 1400 | 1964.65 | 1627.87 | 521.61 | 341.34 | 1272.84 | 1.28× |

For the first prototype, 12 warm pairs per size (ABBABAAB three
times after warmup) saved 4.18, −0.04, 8.51 and 10.56 ms of OB0
R3 wall time at 200, 400, 600 and 800. The 400 result split six wins
each. At 1,000, 1,200 and 1,400 the initial two pairs saved 26.56,
26.70 and 51.85 ms. The release drops the unused outer padding
clear. With ten recycles and five samples, a warm ABBABAAB against
cc6e2e84 saved 8.58 ms internal on 5CAJ (261) and 54.85 ms on
the 1,033-token four-chain input. Both had 1,024 MSA rows.

For the original 5CAJ chain across five seeds and five samples,
mean Cα pLDDT was 94.75 on stock, 94.62 previously and 94.63 with
fusion. Median Cα RMSD against stock was 0.016 Å with fusion and
0.017 Å previously. Across different stock seeds it was 0.303 Å.
On the synthetic multichain checks, align each chain independently
and match by chain ID, residue number and residue name.

| Input | Median Cα RMSD vs stock before → after (Å) | Maximum after (Å) |
|---|---:|---:|
| OB0 736 | 0.124 → 0.070 | 0.856 |
| OB0 1,033 | 0.507 → 0.343 | 1.212 |
| OB0 1,272 | 0.224 → 0.403 | 1.011 |
| AF3 736 | 0.524 → 0.266 | 1.176 |
| AF3 800 | 1.632 → 1.527 | 1.848 |
| AF3 1,200 | 0.949 → 0.773 | 1.629 |

AF3 mean chain pLDDT fell from 84.00 to 82.24 at 800 and 79.43
to 78.05 at 1,200. Stock scored 81.12 and 78.37. The between-seed
stock medians for independently aligned chains were 1.49 and
1.98 Å. For residues with stock pLDDT ≥70 at 1,200 the median rose
from 0.148 to 0.168 Å and the maximum rose from 0.402 to 1.046 Å.
The corresponding stock spread had median 0.434 and maximum 1.404 Å.

### Packed short grids and attention descriptors on 114 SMs

On H100 PCIe, the 8-bit `--approx` path can use NEON's packed KV
layout for multiples of four in (384, 448]. Keep the 577–1,400
dispatch and its original fallbacks. For the shorter range require
scaled V, E4M3 Q/K and a complete four-head grid. Disable the extension
with `AF3_DISABLE_PACK400=1`. The two sides of the row-layout probe
share tensor maps, so both dispatchers must support packed stores.

Against 9a7bb576, four warm pairs at 400 saved 33.7 ms OB0 wall
(1.043×) and 84.4 ms AF3 internal (1.066×). Disabling only the
extension cost 11–59 ms of OB0 trunk time at 388, 404, 420, 424,
444 and 448. At 384, 398 and 452 all 19 files matched with the
extension on and off. These timings include the full recycle count,
five samples and 200 diffusion steps.

For the synthetic 400-token dimer, match stock seeds 0–2 and sample
indices, then fit each 200-residue chain separately. The table gives
median / 90th percentile Cα RMSD in Å across 30 chain comparisons.
The stock spread pools 300 ordered comparisons across distinct seeds.

| Model | Previous vs stock | Packed vs stock | Stock spread | Packed vs stock, stock pLDDT ≥70 |
|---|---:|---:|---:|---:|
| OB0 R3 | 0.263 / 1.343 | 0.310 / 1.731 | 1.368 / 2.038 | 0.134 / 0.272 |
| AF3 R10 | 0.227 / 1.071 | 0.391 / 1.042 | 1.296 / 1.964 | 0.086 / 0.163 |

WARP's C182 reuses WGMMA descriptors. A 32-byte step adds two
16-byte units. For half V, start at the last fragment and add positive
offsets so the address and distance to the ones tile change together.
This saves integer instructions with identical Tensor Core work,
memory traffic and launch count. The compute and bandwidth lower bounds
therefore stay fixed. In two 24-pair sweeps across both layouts at
1,000, 1,200 and 1,400 the isolated kernel gained 2.3% in 8-bit and
0.7% in 16-bit. The single-fence variant ran slower. Over 600–1,400
in approximate mode, paired full folds gained 0.28% OB0 wall and
0.23% AF3 internal in 8-bit. Treat 16-bit as flat. A 600-token OB0
wall outlier cost 46.6 ms in the initial two pairs, then eight new
pairs saved 1.3 ms on average.

### Overlap the first resident bias tile with the end of QKVG

In OpenBind-0 8-bit `--approx`, the projection produces the Q/K/V
and gate tensors. Token attention can initialize its barriers and
start reading the first 64 by 64 FP16 bias tile while that projection
finishes. The producer owns the first transaction and advances its
slot counter once. All consumers still wait on the same barriers.
A lazy pair refresh can write the bias, so keep that read after the
dependency wait whenever `tc.pn16` is set. Use
`AF3_DISABLE_VT_EARLY_BIAS=1` to defer the load in both cases.

The first tile is 8 KiB per CTA, about 105 ns at 78 GB/s per SM.
There is no change in FLOPs, bytes or launch count. The opportunity
comes from hiding the first transfer and setup latency. In paired
CUDA Graph replays with the projection and attention together,
prefetching one tile gained 1.7–4.1%. Two and three early loads
lost ground at 1,000 and 1,200.

For R3, five samples and 200 steps, each row below reports the
median paired savings in ms when only the load timing changes in
the same binary. One warm-up per arm precedes ABBA BAAB rounds.

| Tokens | Pairs | Diffusion | Wall |
|---:|---:|---:|---:|
| 200 | 16 | 3.15 | 2.10 |
| 400 | 16 | 4.40 | 3.85 |
| 600 | 8 | 2.30 | 2.95 |
| 800 | 8 | 4.35 | 0.43 |
| 1,000 | 8 | 0.20 | 0.26 |
| 1,200 | 8 | 2.05 | 0.66 |

The geometric mean of the six median paired wall ratios was
1.0021×. Treat the long-input wall changes as noise. A second
comparison against 313672ca gave 1.0032× over four pairs per
length. The 1,400-token case uses a separate kernel.

For the token probe, match the transfer width to the selected
kernel. The paired wide layout expects 48 channels. A 32-channel
map leaves its transaction barrier waiting forever. Set this up
independently for each revision under comparison.

### Keep sensitive OpenBind-0 blocks in half when packing token Q and K

Adapt NEON's E4M3 attention to the signed 144-row projection for
OpenBind-0 8-bit `--approx`. The two kernels communicate through
a separate scratch buffer of 2,048 bytes per padded row. The original
allocation still carries the gate. Apply query bias and the base-two
softmax scale before conversion. Each CTA writes four heads through
two TMA stores. Pad 48 channels to 64 with zeros so two K32 instructions
cover every head. V, gate and pair bias keep their previous formats.
Set the dynamic shared memory attribute once per kernel specialization,
including the Q/K format, since one fold uses both.

Per 64-row tile for one head across five samples, a Q or K read
falls from 30,720 to 20,480 bytes. At 78 GB/s per SM this reduces
the transfer floor from 394 to 263 ns. A full 64 by 64 QK tile
per sample takes 393,216 half FLOPs or 524,288 padded E4M3 FLOPs.
At measured whole-device rates of 743 and 1,391 TFLOP/s the compute
floor ratio is about 1.40×. The conversion shuffles and shared
memory barriers cost time, especially at short lengths. Keep the
short E4M3 projection and the six-warpgroup schedule unchanged.

Block zero already takes another path. Leave zero-based blocks 6–8
in half for QK. Earlier layer ablations on the NEON projection
implicated block 8 and its neighbors. The table shows median Cα
RMSD in Å after fitting each chain independently using only stock
Cα pLDDT ≥70. The synthetic inputs contain 200-residue repeats.
Match seeds 1–5 and five sample indices to stock. The spread
column compares each stock seed to the next, wrapping 5 to 1.
The last column reports median wall savings in four warm pairs
against 1e8ed28b on the H100 PCIe.

| Tokens | Stock spread | Half QK | Packed throughout eligible blocks | Keep 6–8 in half | Saved ms |
|---:|---:|---:|---:|---:|---:|
| 400 | 0.226 | 0.151 | 0.393 | 0.177 | 9.2 |
| 600 | 0.221 | 0.173 | 0.439 | 0.185 | 14.0 |
| 800 | 0.231 | 0.235 | 0.559 | 0.289 | 23.5 |
| 1,000 | 0.200 | 0.179 | 0.582 | 0.229 | 40.2 |
| 1,200 | 0.270 | 0.280 | 0.695 | 0.283 | 30.1 |

At 800–1,200 the confident-residue median still exceeds stock
seed spread. With all residues included the median was below stock
seed spread at all five lengths. These checks cover internal chain
geometry only. They do not establish interface accuracy.

Use `AF3_DISABLE_VT_QK8=1` to restore half QK on this path. On
12 extra lengths from 384 to 1,208 the switch reproduced the previous
release byte for byte. The enabled path reproduced the prototype.
The signed projection probe compares the packed rows, zero padding,
V, gate and untouched guards to a cuBLAS integer product with a
separate conversion kernel. The oracle uses the host's query scale
to avoid device fast-math rounding differences at conversion ties.

### Pair adjacent atom heads on Hopper

The four warps in a block handle two heads. Each head contributes
32 query rows and 32 channels. The two heads share a single 128-byte
swizzled tensor map for K and V. Each transfer fetches both heads
at once. Set L2 promotion to 128 bytes for this map only.

The Q × K product pads each query with zeros in the other head's
channels. Four dense m64n128k16 instructions cover all 128 keys.
After the original FP32 softmax and row sums, eight dense m64n64k16
products compute P × V. Each warp uses only its own head's columns.
A runtime column offset made ptxas spill 64 bytes in each direction
in the standalone probe. Branching by head before the unrolled stores
makes both sets of offsets constant and eliminates those spills.
Apply the original FP32 sigmoid and round the gated result once.
This adapts WARP's one-warpgroup probe (28227ab8, Fable and Gemini).

The dispatch requires the 114-SM Hopper path, five samples, four heads,
32 queries and 128 consecutive valid keys per window. The host checks
every window. Irregular or masked keys still use the gather path.
Set `AF3_DISABLE_ATOM_PAIR=1` to restore the previous dispatch.
Run `ATOM_PAIR=1 bash dev/probes/atom_attention.sh 50 100 150 200 250 300 350`
to compare both bias formats and check all output words.

At 350 subsets, reading Q/G, K/V and BF16 bias once each and writing
the result once costs 68.81 MB of reads and 14.34 MB of writes.
The cold memory floor is about 42.5 µs at 1,949/1,986 GB/s.
The two dense products each execute 3.67 GFLOP across the 3,500
blocks, about 9.9 µs in total at 743 TFLOP/s. The launch count
stays fixed. With six rotating bias buffers the isolated kernel
geometric means over 50 to 350 subsets were 1.097× for FP32 bias
and 1.101× for BF16 bias. A warp-level MMA value product measured
1.090× and 1.110× respectively. Delaying gate loads until after
the value product gave no consistent advantage.

Both production variants use 126 registers with zero local memory.
The grid runs samples first, then subsets, then head pairs. Reversing
the subset order and running head pairs first lost all 14 isolated
comparisons. The sparse alternative also matched the original outputs
but lost 0.78% in two fresh-process runs of OpenBind-0 at 1,000
tokens (32 warm calls per arm). The mean diffusion clock fell from
1,349 to 1,334 MHz. The production candidate uses dense products only.

Against 0874a43b on H100 PCIe, the geometric mean of the per-length
median paired speedups in 8-bit `--approx` was 1.00174× for OB0 wall
time and 1.00101× for AF3 internal time. At 1,400 tokens OB0 diffusion
saved 11.3 ms, but total wall time rose 1.6 ms. Separate sweeps gave
1.00150× and 1.00044×. These are small effects. All 19 files matched
byte for byte in each of 56 comparisons. The AF3, AF2 and EF2 gates
passed. The eight-seed ligand checks matched all 123 files in each
approximate precision.

#### OB0 wall time in milliseconds with three recycles

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 421.23 | 477.09 | 391.28 | 465.62 |
| 400 | 1643.77 | 929.74 | 1085.05 | 792.29 | 1058.52 |
| 600 | 3106.51 | 1691.19 | 1942.27 | 1385.46 | 1818.37 |
| 800 | 5164.52 | 2718.47 | 3148.93 | 2152.96 | 2886.03 |
| 1000 | 7938.60 | 4034.82 | 4669.82 | 3093.90 | 4243.05 |
| 1200 | 11492.65 | 5781.45 | 6742.97 | 4340.16 | 6093.61 |
| 1400 | 16152.59 | 7909.23 | 9327.18 | 5872.92 | 8342.16 |
| Geomean | | 1.86957× | 1.61392× | 2.32176× | 1.73612× |

#### AF3 internal time in milliseconds with ten recycles

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 553.20 | 622.30 | 540.50 | 613.70 |
| 400 | 2683.30 | 1424.20 | 1661.70 | 1300.80 | 1639.50 |
| 600 | 5493.60 | 2839.85 | 3319.35 | 2442.65 | 3093.05 |
| 800 | 9790.20 | 4920.80 | 5791.15 | 4068.05 | 5331.95 |
| 1000 | 15623.00 | 7722.85 | 9082.15 | 6180.15 | 8187.50 |
| 1200 | 23465.00 | 11584.05 | 13662.20 | 9171.70 | 12215.35 |
| 1400 | 33648.50 | 16320.55 | 19292.40 | 12498.25 | 17152.15 |
| Geomean | | 1.94263× | 1.66364× | 2.29867× | 1.79035× |

### Packed token attention with six consumer warpgroups

Extend the signed OpenBind-0 projection under 8-bit `--approx`
to feed packed E4M3 queries and keys to the six-warpgroup schedule.
Use that schedule for packed inputs with 16 and 22 query tiles.
Blocks 6–8 still keep Q and K in half. The first block uses its
original projection. Only the 22-tile case adds new rounding.
Keep the existing three-query schedule for 19 tiles.

At 22 query tiles the three-query schedule needs 128 blocks and
leaves 14 for a second wave on the 114-SM H100 PCIe. Grouping
either two samples and three queries or three samples and two
queries gives 19 blocks per head, exactly 304 blocks across 16
heads. Six consumer groups each process just one query tile.
The FP8 layout takes one 4 KiB TMA read per sample and head in
place of 4 KiB plus 2 KiB. Preserve the 6 KiB slot spacing so the
same shared memory holds the gate. Each 64-key score product uses
two k32 WGMMA operations in place of three k16 operations.

Compile `dev/probes/vt_prefetch.cu` as shown in its header and
run with `--six`. The two grids agreed on every byte with padded
packed inputs at 984, 992, 1,000, 1,008, 1,384, 1,392 and 1,400.
The last tile at 984 or 992 uses a 32-key specialization. Masking
the final 16 keys of a 48-key specialization would leave invalid
keys unmasked. The probe also checks that zeroing either packed
Q/K or V changes the output.

Set `AF3_DISABLE_VT_LONG_QK8=1` to restore half inputs above 21
tiles and `AF3_DISABLE_VT_SIX_QK8=1` to restore the three-query
schedule for 16 tiles.

At 1,400 tokens, each head uses six two-sample blocks and thirteen
three-sample blocks. The latter include two partial blocks. The
scheduled Q/K payload for one attention launch falls from
(304 × 6 + 16 × 51 × 22) × 6 KiB to the same number of 4 KiB
panels. At the measured 1,949 GB/s read bandwidth, that is about
20.8 µs of reads before accounting for L2 reuse. The six-group
kernel took 81.8 µs with packed inputs versus 98.3 µs in half
on synthetic data. WARP's suggestion to schedule all three-query
blocks first reduced the competing packed schedule from 113.1 to
100.3 µs in separate runs. The simultaneous six-group control
took 84.5 µs.

Against 6cb46c55, four paired warm OpenBind-0 folds on the H100
PCIe saved a median 1.1 ms at 1,000 tokens and 67.6 ms at 1,400.
At 1,384 and 1,392 the two-pair mean savings were 61.1 and 72.1 ms.
The 984, 992, 1,000 and 1,008 outputs matched the parent. Disabling
long Q/K packing restored the parent outputs at 1,384, 1,392 and 1,400.

The 1,400-token synthetic input has seven copies of a 200-residue
chain. Fit each chain independently and compare corresponding sample
indices across five seeds and five samples. Compare consecutive stock
seeds cyclically for the spread. These are medians over 175 fits.
The last column uses only stock Cα pLDDT ≥70 for both fit and score.

| Comparison | Cα RMSD (Å) | Confident Cα RMSD (Å) |
|---|---:|---:|
| Stock seed spread | 1.497 | 0.232 |
| Previous approximate release vs stock | 0.846 | 0.266 |
| Packed long Q/K vs stock | 0.975 | 0.296 |

The confident-residue median exceeds stock seed spread by 0.064 Å.
This test measures within-chain agreement only. It does not assess
interface accuracy.

Across the two seven-length sweeps, 55 of 56 cases matched all 19
parent outputs. The 1,400-token approximate 8-bit OpenBind-0 fold
matched the paired candidate. The AF3, AF2 and ESMFold2 checks passed.
Both precision modes matched all 123 files in the eight-seed ligand
check. Timings outside the affected cases reflect run-to-run variation.

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 419.97 | 493.45 | 392.26 | 466.65 |
| 400 | 1643.77 | 932.85 | 1080.93 | 794.82 | 1056.67 |
| 600 | 3106.51 | 1697.26 | 1940.14 | 1380.55 | 1821.81 |
| 800 | 5164.52 | 2721.59 | 3149.32 | 2148.68 | 2884.65 |
| 1000 | 7938.60 | 4043.55 | 4676.38 | 3113.61 | 4244.86 |
| 1200 | 11492.65 | 5784.56 | 6778.58 | 4344.44 | 6107.35 |
| 1400 | 16152.59 | 7905.23 | 9336.41 | 5813.04 | 8368.07 |
| Geomean | | 1.86763× | 1.60550× | 2.32268× | 1.73422× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 548.20 | 619.50 | 540.70 | 611.60 |
| 400 | 2683.30 | 1421.90 | 1656.60 | 1305.40 | 1640.00 |
| 600 | 5493.60 | 2830.20 | 3317.65 | 2430.60 | 3101.50 |
| 800 | 9790.20 | 4912.25 | 5792.65 | 4049.25 | 5329.75 |
| 1000 | 15623.00 | 7723.70 | 9054.95 | 6113.95 | 8198.25 |
| 1200 | 23465.00 | 11584.15 | 13654.50 | 9179.00 | 12199.55 |
| 1400 | 33648.50 | 16262.10 | 19332.95 | 12515.00 | 17152.15 |
| Geomean | | 1.94800× | 1.66586× | 2.30337× | 1.79056× |

### Overlapping the token projections on H100 PCIe

Adapt NEON b1cbd973 to the OpenBind-0 five-sample 8-bit
`--approx` path. Preload weights during the previous kernel, wait
for its activations, then issue four k32 WGMMA operations per
128-channel panel. Reuse shared memory only after all consumer
warpgroups retire the previous panel. Carrying the accumulator
between panels changes rounding relative to cuBLASLt. Set
`AF3_WAVE8_MASK=0` to restore the previous dispatch. Bits 1 and 2
enable the output and down projections independently.

| Tokens | Rows × output channels per block | Grid | Stages | Median diffusion saved | Median wall saved |
|---|---|---|---:|---:|---:|
| 600 | 160 × 128 | 19 × 6 | 6 | 14.2 ms | 15.9 ms |
| 800 | 144 × 192 | 28 × 4 | 5 | 30.6 ms | 29.1 ms |
| 1,200 | 160 × 256 | 38 × 3 | 4 | 19.7 ms | 19.6 ms |

Each grid fits one wave on 114 SMs. At 800 tokens the output
projection reads 4,000 × 768 activation bytes and 768 × 768 weight
bytes and writes 4,000 × 768 half values. At 1.949 TB/s read and
1.986 TB/s write that takes 4.97 µs with no cache reuse. Doubling
the input width raises the down projection estimate to 6.85 µs.
In a 24-block rotation the two projections took 8.59 and 13.62 µs
versus 10.64 and 15.25 µs for cuBLASLt. Four paired warm folds per
length gave a 1.00992× geometric mean over the three affected lengths.

Fit each 200-residue chain independently across five seeds and five
samples. Each cell gives the median Cα RMSD in Å over all residues
and then over residues with stock Cα pLDDT ≥70, refitting the subset.

| Tokens | Stock seed spread | Previous vs stock | New vs stock |
|---|---:|---:|---:|
| 600 | 1.228 / 0.221 | 0.431 / 0.185 | 0.462 / 0.203 |
| 800 | 1.630 / 0.231 | 1.311 / 0.289 | 1.231 / 0.272 |
| 1,200 | 1.406 / 0.270 | 1.305 / 0.283 | 1.305 / 0.295 |

The confident subset exceeds stock seed spread at 800 and 1,200
tokens by 0.041 and 0.025 Å. These synthetic tests measure
within-chain agreement. They do not measure interface quality.

Run `PROJ_WAVE=1 bash dev/probes/dgemm90_fp8.sh` with and without
`PROJ_STRESS=1`. Both projections matched the continuous-accumulation
reference byte for byte at ten lengths from 584 through 1,208,
including partial row tiles. Turning off both projections restored
all 19 parent outputs at 600, 800 and 1,200 tokens.

Of the 56 sweep cases, 53 matched the parent. The other three matched
the paired approximate candidate. All three model checks passed,
and both ligand checks reproduced all 123 files. Changes in timing
for unmodified paths reflect run-to-run variation.

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 421.67 | 476.24 | 391.55 | 466.02 |
| 400 | 1643.77 | 928.32 | 1082.43 | 790.82 | 1059.74 |
| 600 | 3106.51 | 1687.05 | 1944.07 | 1366.69 | 1820.83 |
| 800 | 5164.52 | 2722.91 | 3147.14 | 2124.87 | 2903.92 |
| 1000 | 7938.60 | 4038.85 | 4683.67 | 3094.98 | 4273.74 |
| 1200 | 11492.65 | 5790.99 | 6742.46 | 4345.64 | 6081.44 |
| 1400 | 16152.59 | 7908.23 | 9336.19 | 5816.19 | 8315.25 |
| Geomean | | 1.86925× | 1.61391× | 2.33374× | 1.73326× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 547.90 | 622.50 | 541.70 | 609.10 |
| 400 | 2683.30 | 1426.70 | 1661.30 | 1299.20 | 1629.70 |
| 600 | 5493.60 | 2838.30 | 3316.05 | 2430.95 | 3092.20 |
| 800 | 9790.20 | 4919.95 | 5795.15 | 4075.20 | 5347.95 |
| 1000 | 15623.00 | 7724.15 | 9098.10 | 6171.50 | 8193.10 |
| 1200 | 23465.00 | 11590.30 | 13676.25 | 9195.60 | 12250.45 |
| 1400 | 33648.50 | 16342.60 | 19343.05 | 12519.75 | 17142.25 |
| Geomean | | 1.94444× | 1.66241× | 2.29839× | 1.79236× |

### Mixed output and down projection tiles

WARP suggested combining 192 × 192 and 128 × 256 tiles inside
one grid. For the 1,000-token OpenBind-0 fold, five samples give
5,008 rows after alignment to 16. Use 26 stripes of 128 rows for
the first 3,328 rows and nine stripes of 192 for the remainder.
Three blocks per narrow stripe and four per wide stripe give
114 blocks, one per SM. Both shapes need 384 × 128 bytes per
pipeline stage. Launch the 36 square tiles first. All threads
participate in the grid dependency before the fourth warpgroup
exits on square tiles.

The mixed grid covers 5,056 physical rows versus 5,184 for the
uniform 192 × 192 grid. It uses 114 of 114 SMs versus 108. The
two grids have the same continuous accumulation order. Like the
other one-wave projections, this changes rounding from cuBLASLt
and runs only on the 8-bit OpenBind-0 `--approx` path.

| 1,000 tokens | cuBLASLt | Uniform | Mixed |
|---|---:|---:|---:|
| Output projection (µs) | 12.26 | 11.67 | 11.04 |
| Down projection (µs) | 20.23 | 19.48 | 18.71 |

Four paired warm folds against 6975958f saved a median 28.3 ms
wall and 22.0 ms diffusion. In a separate comparison against the
uniform grid the mixed schedule won seven of eight pairs, saving
a median 5.4 ms wall and 3.0 ms diffusion. One 28.2 ms loss
reduced the mean wall saving to 1.7 ms. The two grids produced
identical files. The standalone projection probe matched the
continuous reference at 984, 992, 1,000 and 1,008 tokens with
ordinary and stress inputs.

Fit each 200-residue chain separately over five seeds and five
samples. The medians below use 125 independent fits per comparison.
The confident subset uses stock Cα pLDDT ≥70 for both fit and score.

| Comparison | Cα RMSD (Å) | Confident Cα RMSD (Å) |
|---|---:|---:|
| Stock seed spread | 1.420 | 0.200 |
| Previous approximate release vs stock | 0.908 | 0.229 |
| Mixed projection vs stock | 0.918 | 0.246 |

The confident subset exceeds stock seed spread by 0.046 Å.
These measurements do not establish interface accuracy.

Across both sweeps, 55 of 56 cases matched 6975958f byte for byte.
The 1,000-token 8-bit approximate OpenBind-0 fold matched the paired
candidate. Setting `AF3_WAVE8_MASK=0` restored all 19 parent outputs
at this length. AF3, AF2 and ESMFold2 checks passed. Both eight-seed
ligand checks reproduced all 123 files.

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 421.14 | 478.17 | 391.10 | 468.60 |
| 400 | 1643.77 | 931.10 | 1083.22 | 788.41 | 1059.71 |
| 600 | 3106.51 | 1689.94 | 1942.78 | 1365.11 | 1820.69 |
| 800 | 5164.52 | 2724.34 | 3151.93 | 2126.08 | 2885.13 |
| 1000 | 7938.60 | 4038.45 | 4670.24 | 3067.88 | 4247.75 |
| 1200 | 11492.65 | 5784.28 | 6740.57 | 4328.01 | 6113.34 |
| 1400 | 16152.59 | 7917.21 | 9331.59 | 5810.78 | 8345.70 |
| Geomean | | 1.86822× | 1.61346× | 2.33995× | 1.73283× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 549.40 | 621.80 | 540.40 | 613.40 |
| 400 | 2683.30 | 1424.00 | 1663.60 | 1296.20 | 1640.00 |
| 600 | 5493.60 | 2836.35 | 3323.20 | 2423.45 | 3093.35 |
| 800 | 9790.20 | 4920.45 | 5792.75 | 4059.35 | 5332.75 |
| 1000 | 15623.00 | 7724.10 | 9079.00 | 6179.45 | 8190.50 |
| 1200 | 23465.00 | 11586.85 | 13654.00 | 9173.55 | 12225.45 |
| 1400 | 33648.50 | 16316.80 | 19284.60 | 12517.75 | 17130.10 |
| Geomean | | 1.94490× | 1.66354× | 2.30265× | 1.79036× |

### Selecting token projections independently of QKV

Use the output and down projections from 6975958f and 75ca4087
for five-sample AF3 on the 114-SM H100 PCIe. Also cover the region
just beyond 5,376 padded rows for both AF3 and OpenBind-0. QKV
keeps its existing arithmetic. Both projections use continuous
accumulation across panels, so enable them only for 8-bit
`--approx`. The two mask bits in `AF3_WAVE8_MASK` remain independent.

WARP suggested testing the first height where 28 square stripes
no longer suffice. A 192 × 192 tile needs four blocks per stripe.
The 29th stripe requires 116 blocks. Instead, use 27 square stripes
and two 128 × 256 stripes to cover 5,440 rows in 114 blocks.
The first 108 blocks cover rows starting at 256. Six rectangular
blocks cover rows 0 through 255. This is separate from the
1,000-token split at 3,328 rows. Both shapes use 196,608 bytes
of shared memory for four input stages per block.

Run `PROJ_WAVE=1 bash dev/probes/dgemm90_fp8.sh` with and without
`PROJ_STRESS=1` to check the continuous-accumulation reference.
All four aligned heights 5,392, 5,408, 5,424 and 5,440 matched at
both input widths. On the isolated 5,392-row panel the mixed grid
took 11.57 and 18.56 µs versus 17.11 and 29.91 µs for uniform
square tiles and 11.85 and 19.14 µs for cuBLASLt. The previous
release uses cuBLASLt in this band.

#### Paired warm folds against 75ca4087

Medians over four pairs in milliseconds. Use internal time for AF3
with ten recycles and wall time for OpenBind-0 with three recycles.
The two additional lengths do not enter either geometric mean.

| Model | Tokens | Diffusion saved | Full fold saved |
|---|---:|---:|---:|
| AF3 | 600 | 6.15 | 6.15 |
| AF3 | 800 | 29.25 | 28.20 |
| AF3 | 1,000 | 11.95 | 16.45 |
| AF3 | 1,080 | 26.10 | 32.50 |
| AF3 | 1,088 | 19.40 | 27.65 |
| AF3 | 1,200 | 1.75 | 12.40 |
| OpenBind-0 | 1,080 | 20.25 | 24.15 |
| OpenBind-0 | 1,088 | 17.90 | 21.35 |

The 1,200-token AF3 change is small. One pair lost 0.1 ms in
diffusion and 3.5 ms overall. Trunk and confidence timing also
varies between runs.

#### Within-chain checks

Each cell gives median Cα RMSD in Å over all residues and then
over the subset with stock Cα pLDDT ≥70. Fit each chain and
each subset separately across five seeds and five samples.
The synthetic chains have 200 residues at the standard lengths,
180 at 1,080 and 136 at 1,088.

| Model | Tokens | Stock seed spread | Previous vs stock | New vs stock |
|---|---:|---:|---:|---:|
| AF3 | 600 | 1.406 / 0.246 | 0.469 / 0.146 | 0.614 / 0.142 |
| AF3 | 800 | 1.612 / 0.296 | 1.266 / 0.278 | 1.154 / 0.254 |
| AF3 | 1,000 | 1.616 / 0.321 | 1.100 / 0.185 | 1.131 / 0.201 |
| AF3 | 1,200 | 1.944 / 0.375 | 1.630 / 0.315 | 1.556 / 0.326 |
| OpenBind-0 | 1,080 | 1.299 / 0.259 | 1.172 / 0.234 | 1.253 / 0.234 |
| OpenBind-0 | 1,088 | 3.114 / 0.885 | 2.607 / 0.717 | 2.747 / 0.758 |

The 1,080-token OpenBind-0 mean Cα pLDDT was 1.441 points below
stock, similar to the previous 1.442-point difference. The 1,088
input has substantial variation between stock seeds. These checks
do not assess relative placement of the chains.

The AF3 approximate 8-bit sweep was flat at 2.30214× against
2.30265× previously. The 600-token sweep rose by 18.05 ms.
Six additional warm pairs with the initial order reversed saved
a median 8.5 ms at 600 and 28.25 ms at 800. All twelve pairs
favored the new kernel. The tables retain the original sweep.
The gains at 1,080 and 1,088 are outside the seven-length metric.

All 28 OpenBind-0 sweep cases and 24 AF3 cases reproduced the
parent outputs. The four remaining approximate AF3 folds matched
the paired candidate. Disabling both projections restored all 19
parent outputs in each of the six within-chain cases. AF3, AF2
and ESMFold2 checks passed. Both ligand checks matched all 123 files.

#### Atom fusion experiment

A separate experiment carried the FP32 atom residual from the
80-row feed-forward block directly into the next QKV projection.
Each of ten variants matched the residual, QG and KV bytes with
and without a mask across six rotating conditioning sets at
24,000, 32,000, 40,000, 48,000 and 56,000 atom rows. The best
geometric mean was 0.925×. Splitting the epilogue reduced spills
but did not recover the loss. Two simultaneous projection rounds
and TMA stores of 64 × 16 × 5 values were also slower. Retain
the separate QKV kernel on the 114-SM card.

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 421.18 | 476.90 | 391.25 | 467.60 |
| 400 | 1643.77 | 929.77 | 1083.25 | 788.51 | 1059.89 |
| 600 | 3106.51 | 1689.93 | 1941.10 | 1371.35 | 1820.61 |
| 800 | 5164.52 | 2720.84 | 3152.09 | 2129.15 | 2887.03 |
| 1000 | 7938.60 | 4035.25 | 4675.97 | 3068.26 | 4247.96 |
| 1200 | 11492.65 | 5787.85 | 6732.08 | 4327.82 | 6090.22 |
| 1400 | 16152.59 | 7906.43 | 9333.34 | 5815.57 | 8345.52 |
| Geomean | | 1.86933× | 1.61422× | 2.33747× | 1.73410× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 549.80 | 623.80 | 540.00 | 612.50 |
| 400 | 2683.30 | 1423.50 | 1663.50 | 1294.50 | 1637.30 |
| 600 | 5493.60 | 2836.55 | 3322.00 | 2441.50 | 3089.85 |
| 800 | 9790.20 | 4920.00 | 5799.90 | 4047.00 | 5331.50 |
| 1000 | 15623.00 | 7726.85 | 9073.50 | 6174.45 | 8175.75 |
| 1200 | 23465.00 | 11580.40 | 13641.40 | 9172.85 | 12229.15 |
| 1400 | 33648.50 | 16314.70 | 19276.05 | 12519.40 | 17166.05 |
| Geomean | | 1.94489× | 1.66306× | 2.30214× | 1.79136× |

### Signed AF3 token projections and the 112-row output schedule

For five-sample protein folds on the 114-SM H100 PCIe, reuse the
OpenBind-0 signed QKVG projection in AF3 8-bit `--approx`. The
existing compact residual, row-count and layout checks still apply.
Block zero uses the original projection. Later blocks quantize
activations per row and weights per channel, accumulate in S32,
then scale to half. Feed the transposed E4M3 values to attention
where available. AF3 keeps Q and K in half. OpenBind-0 retains
its existing packing rule. Set `AF3_DISABLE_MIX144=1` to disable
the mixed projection.

At 400 tokens, 2,000 rows fit 18 stripes of 112. Each stripe uses
six CTAs, each producing 128 channels with two warpgroups. Launch
108 blocks and preload five weight panels. For output and down,
carry FP32 accumulators between panels. This changes rounding.
`AF3_WAVE8_MASK=0` disables the schedule. The output and down
bits are 1 and 2. At 400 tokens, set both environment controls to
restore the previous AF3 path. For OpenBind-0 use only the wave mask.

For the output projection, read 2,000 × 768 activation bytes and
768 × 768 weight bytes and write 2,000 × 768 half values. At
1.949 TB/s read and 1.986 TB/s write, the no-reuse estimate is
2.64 µs. Doubling the input width gives 3.73 µs for down. In
three rotations of 24 sets of weights, median standalone times
were 5.72 and 8.26 µs versus 7.12 and 9.19 µs for cuBLASLt.
The six-stage versions took 5.90 and 8.43 µs.

#### Experiments behind the dispatch

At 400 tokens, six consumer warpgroups with a 16-key final tile
beat one-query attention in isolation by 1.071×. Twelve warm
OpenBind-0 pairs matched all 19 files, but median diffusion rose
5.2 ms and wall time rose 7.2 ms. Keep one-query attention.

At 800 tokens, packing AF3 Q/K except in blocks 6–8 saved another
21.8 ms of diffusion but lowered mean Cα pLDDT by 0.983 relative
to stock. WARP suggested protecting blocks based on query/key
weight magnitudes. Restoring the original projection in block 8,
blocks 6–8, block 3, or blocks 3 and 8 gave changes of −0.939,
−1.016, −1.051 and −0.846. Keeping all Q/K in half after the
signed projection gave −0.088. In the same comparison at 1,400
tokens, the change improved from −1.375 to −0.076.

#### Paired timing against 51916eb6

Interleave warm folds on the same GPU. Each cell reports the
median paired saving in milliseconds. Use internal time for AF3
and wall time for OpenBind-0. The comparison at 400 includes both
new schedules for AF3 and only the projection schedule for OB0.
For AF3 at 600–1,400, the paired build had only the signed change.
The combined release sweep matched its 19 outputs at each length.

| Model | Tokens | Pairs | Diffusion saved | Total saved | Speedup |
|---|---:|---:|---:|---:|---:|
| AF3 | 400 | 8 | 84.35 | 85.7 | 1.07011× |
| AF3 | 600 | 4 | 105.15 | 104.1 | 1.04456× |
| AF3 | 800 | 4 | 134.15 | 132.15 | 1.03404× |
| AF3 | 1000 | 4 | 195.65 | 201.35 | 1.03364× |
| AF3 | 1200 | 4 | 302.8 | 317.8 | 1.03581× |
| AF3 | 1400 | 4 | 308.5 | 293.5 | 1.02401× |
| OB0 | 400 | 8 | 17.85 | 18.366 | 1.02365× |

#### Five seeds and five samples per seed

Independently align the Cα coordinates of each 200-residue chain.
The two medians in each cell are RMSD in Å over the whole chain
and after refitting residues with stock Cα pLDDT ≥70. Stock spread
compares adjacent seeds with wraparound. The final column is the
mean Cα confidence change from stock. These synthetic repeats
measure within-chain variation and do not test interface quality.

| Model | Tokens | Stock spread | Parent vs stock | Candidate vs stock | ΔpLDDT |
|---|---:|---:|---:|---:|---:|
| AF3 | 400 | 1.393 / 0.221 | 0.383 / 0.098 | 0.500 / 0.199 | -0.119 |
| AF3 | 600 | 1.406 / 0.246 | 0.614 / 0.142 | 0.731 / 0.217 | -0.107 |
| AF3 | 800 | 1.612 / 0.296 | 1.154 / 0.254 | 1.214 / 0.339 | -0.088 |
| AF3 | 1000 | 1.616 / 0.321 | 1.131 / 0.201 | 1.013 / 0.269 | -0.137 |
| AF3 | 1200 | 1.944 / 0.375 | 1.556 / 0.326 | 1.537 / 0.431 | -0.080 |
| AF3 | 1400 | 1.478 / 0.290 | 1.144 / 0.193 | 1.201 / 0.340 | -0.076 |
| OB0 | 400 | 1.410 / 0.226 | 0.372 / 0.177 | 0.346 / 0.175 | +0.119 |

All seven whole-chain medians stayed below the stock seed spread.
On the confident subset, AF3 exceeded the stock median at 800,
1,200 and 1,400 by 0.043, 0.056 and 0.050 Å respectively.

Across both models, 49 of 56 sweep cases matched the parent.
The seven changed 8-bit approximate folds matched the paired runs.
The model gates passed and both ligand checks matched 123 files.

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 418.96 | 476.00 | 392.20 | 468.65 |
| 400 | 1643.77 | 931.44 | 1108.49 | 768.23 | 1061.67 |
| 600 | 3106.51 | 1686.83 | 1950.54 | 1365.48 | 1819.88 |
| 800 | 5164.52 | 2722.04 | 3147.39 | 2127.13 | 2883.45 |
| 1000 | 7938.60 | 4047.59 | 4706.62 | 3071.32 | 4249.44 |
| 1200 | 11492.65 | 5790.95 | 6733.09 | 4339.95 | 6099.43 |
| 1400 | 16152.59 | 7905.84 | 9325.83 | 5850.26 | 8353.73 |
| Geomean | | 1.86970× | 1.60722× | 2.34387× | 1.73284× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 549.30 | 620.00 | 539.80 | 612.30 |
| 400 | 2683.30 | 1423.90 | 1663.50 | 1208.50 | 1635.10 |
| 600 | 5493.60 | 2840.45 | 3323.40 | 2318.05 | 3090.30 |
| 800 | 9790.20 | 4919.00 | 5799.25 | 3899.40 | 5335.50 |
| 1000 | 15623.00 | 7725.05 | 9069.30 | 5977.80 | 8190.90 |
| 1200 | 23465.00 | 11578.60 | 13649.55 | 8878.40 | 12233.55 |
| 1400 | 33648.50 | 16325.50 | 19278.30 | 12240.85 | 17123.90 |
| Geomean | | 1.94466× | 1.66438× | 2.38436× | 1.79162× |

### Shorter packed MSA scans and wider one-wave FP8 projection coverage

On the 114-SM H100 PCIe, inspect chain occupancy independently from
mask equality. A chain needs only one unmasked non-gap cell, even
when it occupies disjoint spans. Compare bit 16 in pairs of cells
using unaligned-safe copies, handle an odd tail and retire the mask
comparison after any mismatch. This applies to every precision mode
that already uses the packed slot draw.

On the EPYC 9334 with 7,740 rows, the isolated scan fell from 1.794
to 0.382 ms at 200 tokens and from 12.614 to 2.779 ms at 1,400.
The standalone host check covered 2,592 cases under ASan and UBSan.
All six device cases in dev/probes/msa_packed.cu matched. In OB0,
the mean warm CUPTI gap between targetFeatK and outerMaskK fell
from 1.95 to 0.63 ms at 200, 3.51 to 0.80 at 400 and 7.00 to
1.17 at 800. The isolated change preserved all output hashes in
12 warm pairs per case. OB0 wall savings averaged −0.55, 1.37 and
5.89 ms respectively. The shortest case was within run noise.

For five samples in 8-bit mode with `--approx`, extend the existing
112 × 128 output and down-projection tiles through 425 tokens.
At 404–425 tokens, 19 stripes × 6 blocks cover all 114 SMs.
At 1,383–1,400 tokens, four warpgroups per block and four stages
cover 37 stripes × 3 blocks with 192 × 256 tiles. At 1,400 tokens
the 7,008 padded rows entail at least one read of the input and
weights and one write of the half output. At 1.949 TB/s read and
1.986 TB/s write, the additive bandwidth estimates are 8.48 and
11.55 µs for reductions over 768 and 1,536 channels. These estimates
exclude cache reuse and overlap with other kernels.

Median diffusion savings over four interleaved warm pairs against
e338d8e5 on the same host, in milliseconds. At 426 the schedule
is unchanged and both models retained identical outputs. At 1,400
the AF3 full-fold mean was 4 ms slower while its paired median
was 6 ms faster on a roughly 12 s fold.

| Tokens | OB0 | AF3 |
|---|---:|---:|
| 404 | 4.90 | 6.45 |
| 416 | 9.00 | 8.85 |
| 425 | 5.50 | 8.50 |
| 426 control | −0.95 | 1.35 |
| 1400 | 13.50 | 11.10 |

For each model compare five seeds with five samples apiece. Fit
Cα positions separately for each chain. These are medians in Å
over chains and samples, with stock seeds compared in cyclic order.
The confident subset uses stock Cα pLDDT ≥ 70 and requires at least
three positions to align. At 425, five 85-residue fragments give
low stock confidence and no usable median on that subset. Report
only the whole-chain result there. Confidence changes are means
over the same matched chain comparisons.

| Model | Tokens | Stock seed spread | Parent vs stock | Wider vs stock | Confident wider vs stock | Δ Cα pLDDT vs stock |
|---|---:|---:|---:|---:|---:|---:|
| OB0 | 416 | 2.321 | 0.297 | 0.361 | 0.074 | +0.175 |
| OB0 | 425 | 11.248 | 6.884 | 7.034 | — | +0.633 |
| OB0 | 1400 | 1.497 | 0.975 | 0.900 | 0.288 | +0.360 |
| AF3 | 416 | 1.864 | 1.028 | 1.011 | 0.107 | +0.050 |
| AF3 | 425 | 13.899 | 6.296 | 6.197 | — | +1.398 |
| AF3 | 1400 | 1.478 | 1.201 | 1.234 | 0.352 | −0.145 |

At all six model and length combinations, `AF3_WAVE8_MASK=0`
restored all 19 parent files for the first seed. This comparison
checks local agreement. Relative placement of chains can vary.

Across the seven standard lengths, 54 of 56 outputs were identical
to e338d8e5. The 1,400-token approximate 8-bit cases matched the
separate projection trial. The AF3, AF2 and ESMFold2 checks passed.
Both precision modes with `--approx` matched all 123 ligand files
across eight seeds and 40 samples. The OB0 8-bit approximate
geomean moved from 2.34387× to 2.35194×. The AF3 counterpart
moved from 2.38436× to 2.38189×.

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 420.15 | 474.03 | 390.41 | 464.73 |
| 400 | 1643.77 | 932.45 | 1079.39 | 769.29 | 1057.06 |
| 600 | 3106.51 | 1686.26 | 1938.19 | 1364.38 | 1817.55 |
| 800 | 5164.52 | 2714.74 | 3140.26 | 2124.78 | 2880.23 |
| 1000 | 7938.60 | 4054.72 | 4648.22 | 3060.20 | 4241.21 |
| 1200 | 11492.65 | 5770.46 | 6702.08 | 4319.64 | 6086.00 |
| 1400 | 16152.59 | 7894.63 | 9312.59 | 5788.23 | 8335.83 |
| Geomean | | 1.87032× | 1.62057× | 2.35194× | 1.73815× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 547.80 | 621.70 | 542.30 | 611.30 |
| 400 | 2683.30 | 1423.30 | 1654.00 | 1214.00 | 1638.60 |
| 600 | 5493.60 | 2833.55 | 3317.20 | 2325.10 | 3096.95 |
| 800 | 9790.20 | 4920.40 | 5808.15 | 3909.85 | 5322.30 |
| 1000 | 15623.00 | 7722.90 | 9092.50 | 5973.85 | 8164.10 |
| 1200 | 23465.00 | 11565.35 | 13660.00 | 8851.30 | 12208.10 |
| 1400 | 33648.50 | 16326.20 | 19342.30 | 12193.25 | 17120.20 |
| Geomean | | 1.94652× | 1.66359× | 2.38189× | 1.79300× |

### Compact residuals in the four-tile monomer band

For a 193–201 token monomer, five samples give 976–1,008 padded
rows. Seven 144-row tiles times 16 column groups cover 112 SMs.
The 8-bit `--approx` path on 114-SM Hopper now retains the BF16
residual, normalizes into signed bytes with per-row scales and
uses the signed QKV projection after block zero. Store Q and K
as half. Transpose V only when samples align on eight positions.
The first block still uses its original projection. Keep the
original paths for complexes and for other precision modes.
Use `AF3_DISABLE_SHORT_COMPACT=1` to reproduce the earlier path.

At 200 tokens, 12 warm pairs on the H100 PCIe against e338d8e5
all favored the new path for both models. OB0 wall time averaged
394.07 → 383.15 ms and AF3 internal time 540.77 → 513.79 ms.
With the old E4M3 QKV still active, the compact residual and
normalization saved 7.32 ms of OB0 diffusion time. Switching QKV
to signed bytes saved another 3.12 ms in a separate comparison.
AF3 starts with a different projection. Its combined move to
compact state and scaled E4M3 saved 24.19 ms in diffusion. Adding
signed QKV alone saved a median 3.40 ms but cost 0.84 ms on
average, including one 329.9 ms sample. Reversing the start order
in a second 24 pairs saved 2.75 ms median and 2.06 ms mean.

Three alternate attention grids at 200 tokens, half Q/K and
transposed V preserved the outputs. With 224-element bias stride,
80 blocks per grid reduced kernel time from 9.66 to 9.37 µs,
112 from 9.38 to 9.12 and 160 from 9.60 to 9.33. Full-fold
diffusion results varied by model. Leave all three out.

A separate signed normalization probe kept all BF16 state bytes,
signed activations and FP32 row scales unchanged. One warp per
sample needed 72 registers instead of 32 and reached 0.974×
over the seven lengths. Sharing FP32 gate, scale and shift in a
480-thread block reached 0.919×. With the production conditioning
strides, reusing registers across two, three or five samples gave
0.956×, 0.915× and 0.893×. Padding both row strides by 256 half
elements gave 1.0003×. Keep one 96-thread block per sample and token.

#### Short-input comparisons against e9f7bdae

Median paired savings are OB0 wall time or AF3 internal time with
five samples and 200 diffusion steps. Use 12 pairs at 200 tokens
and four at each other length. Both models kept identical files at
192 and 202 tokens. Within the new range, disabling the short path
restored all 19 parent files for the first seed in each case.

For five seeds and five samples per seed, align each monomer's Cα
coordinates to stock. Compare adjacent stock seeds cyclically.
Report the median RMSD across 25 fits in Å and the mean change in
Cα pLDDT. AF3 moves farther from stock than the previous build at
each of these lengths. The median stays below stock seed variation.

| Model | Tokens | Saved ms | Stock seed spread | Parent RMSD | New RMSD | New Δ pLDDT |
|---|---:|---:|---:|---:|---:|---:|
| OB0 | 193 | 11.57 | 0.347 | 0.121 | 0.079 | −0.020 |
| OB0 | 196 | 6.89 | 0.398 | 0.117 | 0.069 | −0.026 |
| OB0 | 200 | 9.50 | 0.441 | 0.108 | 0.076 | +0.322 |
| OB0 | 201 | 5.09 | 0.428 | 0.123 | 0.103 | +0.369 |
| AF3 | 193 | 38.35 | 0.273 | 0.032 | 0.133 | −0.250 |
| AF3 | 196 | 32.50 | 0.355 | 0.030 | 0.124 | −0.229 |
| AF3 | 200 | 28.85 | 0.378 | 0.039 | 0.141 | −0.292 |
| AF3 | 201 | 32.55 | 0.413 | 0.040 | 0.143 | −0.445 |

AF3, AF2 and ESMFold2 checks passed. Both 8-bit and 16-bit
approximate ligand audits matched all 123 files from eight seeds.
These ligand inputs bypass the short monomer projection. Across
the seven standard lengths, 54 of 56 cases were byte-identical
to e9f7bdae. Only 8-bit approximate results at 200 tokens changed.
Both matched the independent prototype. In this mode the AF3
geomean rose from 2.38189× to 2.39828×. The OB0 geomean rose
from 2.35194× to 2.35710×.

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 419.46 | 476.96 | 379.91 | 468.98 |
| 400 | 1643.77 | 929.20 | 1082.54 | 769.60 | 1058.35 |
| 600 | 3106.51 | 1684.50 | 1936.70 | 1367.68 | 1814.19 |
| 800 | 5164.52 | 2713.96 | 3141.47 | 2127.84 | 2876.08 |
| 1000 | 7938.60 | 4020.49 | 4664.19 | 3061.86 | 4233.91 |
| 1200 | 11492.65 | 5770.79 | 6723.31 | 4319.23 | 6085.50 |
| 1400 | 16152.59 | 7892.43 | 9322.02 | 5830.17 | 8345.79 |
| Geomean | | 1.87437× | 1.61680× | 2.35710× | 1.73656× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 549.30 | 622.50 | 509.80 | 614.50 |
| 400 | 2683.30 | 1423.00 | 1666.20 | 1223.30 | 1636.30 |
| 600 | 5493.60 | 2835.50 | 3321.25 | 2337.60 | 3092.40 |
| 800 | 9790.20 | 4922.80 | 5790.90 | 3908.00 | 5326.75 |
| 1000 | 15623.00 | 7725.80 | 9079.90 | 5971.55 | 8187.10 |
| 1200 | 23465.00 | 11576.70 | 13647.85 | 8862.75 | 12224.35 |
| 1400 | 33648.50 | 16310.80 | 19281.15 | 12197.50 | 17134.55 |
| Geomean | | 1.94538× | 1.66325× | 2.39828× | 1.79091× |

### Packed widening accumulators in the column transition

NEON and WARP suggested half accumulators for the first projection.
On 114-SM Hopper, protein-only AF3 and OpenBind-0 jobs with FP8 and
`--approx` now use them in the four-slot column weight ring. Each thread
holds two groups of 32 half values in 32 registers instead of 64 float
registers. The same eight WGMMA operations feed 16 packed tanh operations
per half tile. W1 uses a scale target of 25, down from 400, to leave room
for the unscaled dot products. The weight cache distinguishes the two
scales. W2 retains its float accumulators. Set
`AF3_DISABLE_RING_HALF_UP=1` before launch to restore the previous path.

Against 0908f809, the prototype reduced median trunk time at all seven
sizes in paired runs. At 1,400 tokens that saved 23.35 ms for OB0 and
45.35 ms for AF3. The comparison used four warm pairs at 200, 400 and
800 and two elsewhere. Small changes at the short end are within run
noise. These are incremental savings against the parent. The tables
below report stock time divided by candidate time.

With `LF_E8_SAT=1`, no nonfinite values appeared at the packed gate
output or raw up projection at 200, 400, 416 and 1,400 tokens. The counter
includes padding. Hidden E4M3 conversion still clipped up to 10.1 ppm
on OB0. Five seeds with five samples each at 200, 416 and 1,400 gave
median independently aligned chain Cα RMSDs against matched stock of
0.084, 0.323 and 1.001 Å for OB0 and 0.136, 1.048 and 1.105 Å for AF3.
At 1,400 the medians on residues with stock pLDDT ≥70 were 0.299 and
0.378 Å, above the stock cross-seed medians of 0.232 and 0.290 Å.
These synthetic tests assess within-chain agreement only.

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 419.06 | 472.82 | 377.94 | 461.56 |
| 400 | 1643.77 | 927.87 | 1098.49 | 769.33 | 1056.86 |
| 600 | 3106.51 | 1685.19 | 1938.75 | 1356.86 | 1809.65 |
| 800 | 5164.52 | 2714.07 | 3145.95 | 2109.59 | 2880.97 |
| 1000 | 7938.60 | 4035.35 | 4662.48 | 3041.33 | 4239.80 |
| 1200 | 11492.65 | 5775.87 | 6727.65 | 4323.81 | 6099.73 |
| 1400 | 16152.59 | 7897.24 | 9314.38 | 5766.53 | 8336.95 |
| Geomean | | 1.87350× | 1.61499× | 2.37019× | 1.74041× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 549.50 | 623.40 | 510.60 | 611.60 |
| 400 | 2683.30 | 1422.90 | 1654.00 | 1203.50 | 1636.70 |
| 600 | 5493.60 | 2833.50 | 3319.10 | 2304.40 | 3087.20 |
| 800 | 9790.20 | 4916.45 | 5793.20 | 3872.70 | 5322.40 |
| 1000 | 15623.00 | 7728.50 | 9079.10 | 5929.30 | 8168.45 |
| 1200 | 23465.00 | 11586.75 | 13654.10 | 8800.70 | 12213.50 |
| 1400 | 33648.50 | 16329.10 | 19293.30 | 12133.75 | 17133.35 |
| Geomean | | 1.94520× | 1.66447× | 2.41806× | 1.79353× |

### Compact residuals for short 16-bit monomers

Allow the compact residual buffer with `--approx --no-fp8` for the
193–201 token monomer band. Keep the 16-bit projections and the original
first block. Set `AF3_DISABLE_SHORT_16=1` to opt out.

At 200 tokens, 24 paired warm runs split evenly between opposite launch
orders gave a median saving of 3.90 ms wall time on OB0 and 3.65 ms
internal time on AF3. Each improved in 21 of 24 pairs. Including one
60 ms AF3 regression, mean savings were 3.57 and 1.53 ms. The isolated
prototype kept all 19 output hashes at 192 and 202. Timings also moved
by several ms at these unchanged controls, so the exact magnitude is
uncertain. Five seeds with five samples at 200 gave median within-chain
Cα RMSD against stock of 0.019 Å for OB0 and 0.016 Å for AF3.

Repeating the 24 pairs with the same production binary and changing
only `AF3_DISABLE_SHORT_16` gave median savings of 3.92 ms on OB0 and
3.15 ms on AF3. Each again improved in 21 pairs.
A separate 200-token control used two chains of 100 tokens each.
For both models all 19 files matched 84ecba21 byte for byte.

In a third test against the published 84ecba21 binary, 32 warm pairs at
200 tokens gave a median 4.04 ms OB0 wall saving (31 wins) and 3.30 ms
AF3 internal saving (28 wins). The full length sweep below times each
build separately. Small differences in unchanged modes and the variation
between paired and separate runs reflect the resolution of that sweep.

The separate sweeps measured 611.6 ms for AF3 at 200 tokens on both
builds, and 461.56 versus 462.94 ms for OB0. The approximate 16-bit
geometric means moved from 1.79353× to 1.79148× on AF3 and 1.74041×
to 1.73926× on OB0. The paired comparisons support a local improvement
only. Six of seven lengths do not use the changed path.

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 433.02 | 474.83 | 380.84 | 462.94 |
| 400 | 1643.77 | 931.13 | 1078.36 | 766.08 | 1057.10 |
| 600 | 3106.51 | 1685.17 | 1936.78 | 1362.22 | 1815.67 |
| 800 | 5164.52 | 2718.44 | 3138.98 | 2107.79 | 2878.76 |
| 1000 | 7938.60 | 4031.90 | 4669.89 | 3047.79 | 4246.13 |
| 1200 | 11492.65 | 5775.32 | 6725.38 | 4325.75 | 6087.11 |
| 1400 | 16152.59 | 7896.47 | 9323.76 | 5775.64 | 8332.20 |
| Geomean | | 1.86367× | 1.61851× | 2.36659× | 1.73926× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 551.20 | 623.60 | 509.90 | 611.60 |
| 400 | 2683.30 | 1424.50 | 1660.50 | 1205.00 | 1638.80 |
| 600 | 5493.60 | 2866.05 | 3320.15 | 2324.70 | 3092.35 |
| 800 | 9790.20 | 4916.60 | 5799.20 | 3873.80 | 5334.25 |
| 1000 | 15623.00 | 7726.75 | 9082.45 | 5938.05 | 8169.65 |
| 1200 | 23465.00 | 11579.00 | 13657.30 | 8815.05 | 12230.15 |
| 1400 | 33648.50 | 16325.50 | 19240.45 | 12134.55 | 17155.75 |
| Geomean | | 1.94116× | 1.66365× | 2.41389× | 1.79148× |

### Fused template blocks and overlapping FP8 projection stores

Fable #556 and WARP c3bfe0b2 showed how to run the template stack
through the fused pair kernels. On the 114-SM H100, use this path
only for eligible 200–1,400-token FP8 `--approx` protein jobs with
no real template in any slot. A real template anywhere in a job
keeps every slot on the original path. Set `AF3_TMPL_PAD=0` to
disable the change.

The stack still reads the evolving pair query and computes the
learned updates, repeat weights and output normalization. Store
each 64-channel row as two bfloat16 copies in its float32 buffer.
Duplicate hidden triangle channels and normalization parameters.
Zero-pad each 16-wide attention head to 32 and multiply Q by √2.
Scale the transition's linear branch by 1/32 and its down weights
by 32 to protect the FP8 hidden activation from clipping. Casting
and accumulation change rounding.

For one-wave FP8 diffusion projections, each warpgroup now packs
its result into its own retired weight stripes after the final
WGMMA wait. Use a 128-thread barrier to start a TMA store as soon
as a 64-row panel is ready. Keep the 112-row tile's original stores.
The projection-only experiment matched all 19 files in all 56
model, size and precision cases. In four paired runs per size
at 400–1,400 tokens it improved diffusion by 0.34% for OpenBind-0
and 0.18% for AF3. Whole-fold changes were under 0.05% on that
paired comparison.

#### Isolated template timing

The same binary ran with padding disabled and enabled in alternating
order. Entries give the median paired time saved in milliseconds.
The geometric mean of per-size median ratios was 1.01435× for
OpenBind-0 wall time and 1.01565× for AF3 internal time.

| Tokens | Pairs per model | OB0 wall | AF3 internal |
|---:|---:|---:|---:|
| 200 | 4 | −0.12 | 3.05 |
| 400 | 4 | 9.68 | 18.90 |
| 600 | 2 | 42.38 | 30.75 |
| 800 | 4 | 23.08 | 62.15 |
| 1000 | 2 | 41.12 | 108.25 |
| 1200 | 2 | 67.98 | 161.25 |
| 1400 | 4 | 93.30 | 249.80 |

#### Within-chain checks

Each chain is a separate crop of 5CAJ chain A. We aligned each
chain independently using Cα coordinates. Values are median RMSD
in Å over five seeds and five samples per seed. The stock spread
pairs adjacent seeds cyclically. Parent and padded compare with
stock at matching seed and sample. The final column refits the
padded comparison on residues with stock Cα pLDDT ≥70.

| Model | Tokens | Chains | Stock spread | Parent | Padded | Padded ≥70 |
|---|---:|---:|---:|---:|---:|---:|
| OB0 | 200 | 1 | 0.441 | 0.084 | 0.080 | 0.061 |
| OB0 | 416 | 2 | 2.321 | 0.323 | 0.388 | 0.079 |
| OB0 | 1400 | 7 | 1.497 | 1.001 | 0.989 | 0.286 |
| AF3 | 200 | 1 | 0.378 | 0.136 | 0.137 | 0.128 |
| AF3 | 416 | 2 | 1.864 | 1.048 | 0.621 | 0.082 |
| AF3 | 1400 | 7 | 1.478 | 1.105 | 1.077 | 0.336 |

At 1,400 tokens, comparing padded directly with parent, median
whole-assembly RMSD was 9.24 Å for OB0 and 11.53 Å for AF3.
Among within-chain pairs less than 15 Å apart with both parent
Cα pLDDT scores ≥70, 99.71% and 99.87% of distances respectively
changed by less than 1 Å. These synthetic tests leave interface
accuracy unresolved.

#### Combined sweep

All 14 FP8 approximate cases matched the isolated template build.
The other 42 cases matched a71fd843 byte for byte. Interleaving
a real 5CAJ template plus three empty slots with an empty-only
job preserved all 19 real-template files in both models. AF3,
AF2 and ESMFold2 gates passed. Both eight-seed ligand checks
matched all 123 files. Runs used five samples and 200 diffusion
steps throughout the seven-size benchmark.

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 419.38 | 475.77 | 381.05 | 463.79 |
| 400 | 1643.77 | 928.48 | 1082.32 | 756.92 | 1056.34 |
| 600 | 3106.51 | 1715.03 | 1938.63 | 1345.78 | 1814.27 |
| 800 | 5164.52 | 2718.33 | 3146.43 | 2089.49 | 2885.63 |
| 1000 | 7938.60 | 4032.36 | 4673.55 | 3002.40 | 4247.22 |
| 1200 | 11492.65 | 5789.08 | 6737.53 | 4234.91 | 6083.56 |
| 1400 | 16152.59 | 7922.01 | 9324.65 | 5662.58 | 8334.78 |
| Geomean | | 1.86677× | 1.61582× | 2.39665× | 1.73858× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 552.30 | 622.90 | 510.00 | 608.50 |
| 400 | 2683.30 | 1424.00 | 1662.70 | 1188.30 | 1636.50 |
| 600 | 5493.60 | 2838.45 | 3321.40 | 2281.65 | 3090.95 |
| 800 | 9790.20 | 4920.15 | 5795.30 | 3821.70 | 5332.90 |
| 1000 | 15623.00 | 7733.85 | 9085.85 | 5828.25 | 8192.35 |
| 1200 | 23465.00 | 11593.15 | 13649.90 | 8642.70 | 12243.00 |
| 1400 | 33648.50 | 16335.15 | 19270.85 | 11870.80 | 17132.60 |
| Geomean | | 1.94243× | 1.66334× | 2.45085× | 1.79269× |

### Half-precision queries and keys in short token attention

Adapt NEON 56c9d729's seven-block schedule to the half Q/K output
of ASTRA's short projection. Each head covers five samples and four
query tiles. Six blocks each cover three (sample, query) pairs by
sharing one query's bias and one sample's keys and values. The last
block covers two pairs. All 112 blocks fit in one wave on the 114-SM
H100. On the existing transposed FP8 value path, use this schedule
only for 193–208 tokens with half Q/K. The producer currently needs
eight-token alignment. Set AF3_DISABLE_SHORT_VT112=1 to compare the
previous schedule. The 16-bit and default paths are unchanged.

Each block loads all four key tiles. A single TMA transfer reads
each 48-channel half tile into a 64-channel shared-memory stride.
Apply query bias and scale in place, overlap QK with the preceding
PV and reuse each query slot for that warpgroup's stores. Keep the
same arithmetic, including the scale on the transposed values.

Build dev/probes/vt_prefetch.cu with the command in its header and
run with --short. Compare graph replays in ABBA BAAB order. At 200
tokens the median per launch fell from 8.07 to 7.45 µs. At 208 it
fell from 7.90 to 6.64 µs. All output bytes matched at 192, 200,
208, 216 and 400. Zeroing V changed the output at each length.
The original default and --six probe modes also passed.

For an end-to-end comparison at 200 tokens, alternate 67e2f4c4
and this build in ABBA BAAB order after warming both. With five
samples and 200 diffusion steps, median OpenBind-0 wall time over
four calls fell from 367.52 to 363.59 ms. AF3 median internal time
fell from 492.50 to 488.05 ms. The two builds matched on all 19
output files for both models. The schedule applies only to the
shortest benchmark length, so expect a small geomean change.

Across the seven lengths, both models and all four modes matched
67e2f4c4 on all 1,064 output files. AF3, AF2 and ESMFold2 passed
their gates. Eight-seed ligand checks matched 123 files in each
approximate mode.

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 420.16 | 474.76 | 374.89 | 462.76 |
| 400 | 1643.77 | 930.84 | 1079.68 | 758.93 | 1056.38 |
| 600 | 3106.51 | 1684.41 | 1936.46 | 1344.01 | 1818.19 |
| 800 | 5164.52 | 2717.62 | 3144.70 | 2081.08 | 2884.01 |
| 1000 | 7938.60 | 4037.95 | 4671.94 | 3005.23 | 4249.65 |
| 1200 | 11492.65 | 5782.01 | 6726.39 | 4234.81 | 6090.24 |
| 1400 | 16152.59 | 7896.80 | 9312.98 | 5664.95 | 8342.70 |
| Geomean | | 1.87129× | 1.61801× | 2.40269× | 1.73808× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 550.40 | 621.10 | 504.50 | 609.00 |
| 400 | 2683.30 | 1424.10 | 1664.10 | 1187.50 | 1637.90 |
| 600 | 5493.60 | 2834.75 | 3321.30 | 2272.60 | 3096.85 |
| 800 | 9790.20 | 4982.20 | 5800.25 | 3814.50 | 5326.20 |
| 1000 | 15623.00 | 7730.55 | 9091.90 | 5823.45 | 8189.35 |
| 1200 | 23465.00 | 11583.80 | 13671.00 | 8632.55 | 12239.40 |
| 1400 | 33648.50 | 16317.00 | 19328.80 | 11881.35 | 17138.90 |
| Geomean | | 1.94091× | 1.66239× | 2.45733× | 1.79217× |

### Pairing FP16 probability fragments for partial key tiles

The linear FP16 grid kernel prepares two adjacent 16-key probability
fragments before each WGMMA fence and issues their products in the
original order. This halves the fence count for a full 64-key step.
A final unpaired fragment gets its own fence. The kernel selects this
schedule for the entire grid when the final key tile has 17–48 keys.
Other shapes and the native exponential use the original schedule.
For a 64-key tail, CUDA 12.8 serialized the paired products on this
114-SM H100 PCIe. At 1,400 tokens that cost about 12% of throughput.

A synthetic comparison with 81fa868f matched all output bytes at
416 affected lengths from 577 to 1,400 tokens. The 1,040 cases cover
both denominator scales, interleaved K/V and packed K/V for multiples
of four. The timing probe alternated twelve pairs of five launches
each at 600, 736, 800, 944, 1,000, 1,169, 1,200 and 1,368 tokens.
The geometric mean across layouts and scales at each length ranged
from 1.013× to 1.028× in the repeat run.

At 1,200 tokens the QK and PV tensor floor per orientation is 1.357 ms
at 743 TFLOP/s for four heads, 1,200 rows, 1,216 padded queries,
1,200 keys and 32 + 40 channels.
With the OpenBind-0 denominator, packed and interleaved K/V took
2.658 and 2.731 ms, or 1.96× and 2.01× that floor including data
movement and softmax.

The paired comparison uses four warm pairs per model and length in
16-bit approximate mode. Positive values are median milliseconds saved
versus 81fa868f. OB0 uses wall time with three recycles and AF3 uses
internal time with ten recycles. Both use five samples and 200 steps.
The 1,400-token case is an unchanged control.

| Tokens | OB0 trunk | OB0 wall | AF3 trunk | AF3 total |
|---|---:|---:|---:|---:|
| 600 | 3.65 | 0.72 | 6.30 | 7.55 |
| 800 | 1.75 | -0.30 | 5.80 | 7.40 |
| 1000 | 12.55 | 12.49 | 15.10 | 18.35 |
| 1200 | 15.50 | 28.36 | 42.35 | 47.10 |
| 1400 | -11.60 | -7.76 | -2.10 | -4.70 |

The seven-length sweeps matched all 1,064 output files across two
models and four modes. The AF3, AF2 and ESMFold2 gates passed. The
eight-seed ligand comparison matched all 123 files in each approximate
mode, including the 40 sample structures per mode.

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 419.34 | 474.78 | 376.79 | 463.71 |
| 400 | 1643.77 | 933.09 | 1083.01 | 759.26 | 1057.15 |
| 600 | 3106.51 | 1687.67 | 1935.09 | 1350.09 | 1817.97 |
| 800 | 5164.52 | 2716.11 | 3140.59 | 2084.79 | 2877.06 |
| 1000 | 7938.60 | 4033.84 | 4674.45 | 3004.26 | 4227.37 |
| 1200 | 11492.65 | 5779.45 | 6726.66 | 4233.69 | 6083.27 |
| 1400 | 16152.59 | 7901.87 | 9327.96 | 5677.93 | 8352.42 |
| Geomean | | 1.87101× | 1.61725× | 2.39807× | 1.73931× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 552.60 | 623.10 | 505.40 | 609.60 |
| 400 | 2683.30 | 1423.50 | 1664.30 | 1188.90 | 1643.90 |
| 600 | 5493.60 | 2832.60 | 3325.25 | 2291.00 | 3096.85 |
| 800 | 9790.20 | 4912.55 | 5801.10 | 3830.15 | 5331.25 |
| 1000 | 15623.00 | 7725.05 | 9083.85 | 5844.55 | 8170.15 |
| 1200 | 23465.00 | 11583.00 | 13658.30 | 8658.05 | 12197.15 |
| 1400 | 33648.50 | 16332.60 | 19290.35 | 11915.15 | 17129.70 |
| Geomean | | 1.94398× | 1.66219× | 2.44874× | 1.79236× |

### Fusing FP8 outer products and the half projection on H100 PCIe

The kernel adapts the persistent schedule from WARP 1d1c1f33. The
input projection writes the left operand in groups of eight tokens
by eight channels. The right operand keeps its original order.
A producer warpgroup supplies three input stages and two weight stages.
Two consumer warpgroups each handle eight by eight token pairs.

Each consumer processes four right tokens at a time. Two groups of
four m64n64k32 FP8 products cover 128 MSA rows. The consumer waits
for the first group, adds its partial in FP32 while the second group
can still run, then waits for the second group and adds its partial.
This keeps the accumulation boundaries used by the regular cuBLASLt
path in the tested shapes. A single running WGMMA accumulator changed
outputs. The kernel rounds the scaled contraction to FP16 in shared
memory and projects it with FP16 weights and FP32 accumulation.
The BF16 residual update preserves the two supported bias orders.

This path applies to unsharded protein AF3 and OpenBind-0 on 114-SM
Hopper with FP8 outer products and a precomputed LayerNorm. It requires
200–1,400 tokens in multiples of eight, at least 256 MSA rows, padded
depth divisible by 128 up to 1,024, a BF16 pair and 64/32/128 channels.
Set `AF3_DISABLE_OPM_FUSED8=1` before starting the process to compare
the existing cuBLASLt path. The default and `--approx` modes share
this schedule.

At seven lengths and seven MSA depths, all 49 synthetic comparisons
matched the reference output bytes. The geometric mean speedup for
input projection through residual update was 1.182× at depth 1,024,
1.452× at 512 and 1.817× at 256. Two separate 1,400-token OB0 memory
comparisons with `--approx` and 10 ms NVML polling both went from
11,760 to 11,598 MiB of sampled peak device usage.

#### Paired measurements against the same binary with fusion disabled

Each cell is a geometric mean across seven lengths. Each length uses
the median of four warm timing ratios from alternating runs. AF3 uses
internal total time and OB0 uses wall time.

| Model | 8-bit mode | Trunk | End to end |
|---|---|---:|---:|
| AF3 | default | 1.00777× | 1.00466× |
| AF3 | approx | 1.00908× | 1.00659× |
| OB0 | default | 1.00791× | 1.00431× |
| OB0 | approx | 1.00855× | 1.00359× |

All 1,064 output files across the two models, four modes and seven
lengths matched 8cc893d3. The first regression run flagged the two
served Intellifold2 comparisons against one cold prediction. The
kernel is disabled for that model. Twelve targeted reruns produced
the same cold PDB hash as the parent, all 24 served comparisons passed,
and the full rerun passed. The initial difference remains unexplained.

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 420.07 | 475.86 | 373.82 | 464.58 |
| 400 | 1643.77 | 928.05 | 1079.82 | 757.93 | 1058.73 |
| 600 | 3106.51 | 1681.72 | 1940.56 | 1344.46 | 1816.69 |
| 800 | 5164.52 | 2705.34 | 3167.49 | 2086.37 | 2874.84 |
| 1000 | 7938.60 | 4010.71 | 4678.63 | 2986.72 | 4229.27 |
| 1200 | 11492.65 | 5758.77 | 6724.50 | 4210.65 | 6072.83 |
| 1400 | 16152.59 | 7866.41 | 9331.11 | 5640.49 | 8347.26 |
| Geomean | | 1.87771× | 1.61458× | 2.40872× | 1.73932× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 550.30 | 621.80 | 502.60 | 609.30 |
| 400 | 2683.30 | 1419.10 | 1663.90 | 1183.80 | 1636.40 |
| 600 | 5493.60 | 2825.05 | 3326.75 | 2276.45 | 3091.85 |
| 800 | 9790.20 | 4904.75 | 5796.60 | 3812.80 | 5316.35 |
| 1000 | 15623.00 | 7700.05 | 9086.35 | 5788.35 | 8150.65 |
| 1200 | 23465.00 | 11522.95 | 13659.55 | 8571.10 | 12203.00 |
| 1400 | 33648.50 | 16224.00 | 19302.15 | 11808.40 | 17153.10 |
| Geomean | | 1.95140× | 1.66258× | 2.46612× | 1.79493× |

### Partial token and alignment tiles in fused FP8 outer products

The packed left operand now rounds its token pitch up to eight.
Extra threads zero the unused rows before reading any input. The right
operand and the output still have exactly n tokens. Both inputs use
the same depth rounded up to 128. Check the combined allocation against
the scratch budget before selecting the fused kernel.

On the 114-SM H100 the same contraction can now take a precomputed
normalization or compute it in the projection. The shape range is
200–4,096 tokens and 256–1,024 MSA rows, with the previous channel,
precision and model checks. The change applies to both FP8 modes.
The seven regular lengths at depth 1,024 already used the fused
kernel with precomputed normalization.

The isolated test filled the packed left buffer with 0xff before
projection. All 108 combinations of six lengths, nine depths and two
normalization paths matched the cuBLASLt reference byte for byte.
The geometric mean speedup over that reference was 1.395× from
projection through residual update. Separate kernel tests at depth
1,024 also matched at 2,048 and 4,096 tokens, with speedups of 1.174×
and 1.159×. Those two sizes stay outside the seven-length results.

For the comparison with f91bf5b6, run two persistent workers at
261, 404, 425 and 426 tokens. Warm each once, then run ABBA BAAB.
For each length take the median of four paired time ratios, then
the geometric mean across lengths. All 304 files matched the parent.
The same hashes also matched the earlier comparison with 8cc893d3.

| Model | FP8 mode | Trunk speedup | Whole fold speedup |
|---|---|---:|---:|
| AF3 | Default | 1.00769× | 1.00370× |
| AF3 | Approximate | 1.00864× | 1.00443× |
| OpenBind-0 | Default | 1.00873× | 1.00214× |
| OpenBind-0 | Approximate | 1.01278× | 1.00302× |

Whole fold uses internal time for AF3 and wall time for OpenBind-0.
These small timing differences apply to the four partial tiles.
The regular seven lengths below serve as controls.

A second test kept the MSA pitch rounded to 64 and let TMA zero-fill
the final partial tile. At 261, 400, 600, 801 and 1,272 tokens, both
normalization paths matched the reference for depths 257, 320, 513,
576, 769, 832, 960 and 1,024. Across the 70 cases with a partial tile,
the smaller allocation gave 0.9895× the speed of explicit padding.
Keep explicit padding when the scratch allocation fits.

Across both models and all four modes the 1,064 seven-length output
files matched f91bf5b6. The AF3, AF2 and ESMFold2 checks passed.
The eight-seed ligand comparisons matched 123 files in each
approximate mode.

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 418.07 | 479.82 | 375.73 | 462.99 |
| 400 | 1643.77 | 925.90 | 1080.38 | 759.54 | 1057.25 |
| 600 | 3106.51 | 1678.61 | 1940.26 | 1343.79 | 1812.46 |
| 800 | 5164.52 | 2706.39 | 3133.48 | 2085.16 | 2874.79 |
| 1000 | 7938.60 | 4011.36 | 4654.94 | 2990.10 | 4239.74 |
| 1200 | 11492.65 | 5763.00 | 6716.67 | 4210.25 | 6088.27 |
| 1400 | 16152.59 | 7880.44 | 9304.82 | 5641.72 | 8391.57 |
| Geomean | | 1.87928× | 1.61716× | 2.40618× | 1.73854× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 550.70 | 622.20 | 505.10 | 610.40 |
| 400 | 2683.30 | 1416.40 | 1661.90 | 1188.20 | 1641.60 |
| 600 | 5493.60 | 2822.55 | 3326.95 | 2278.70 | 3090.25 |
| 800 | 9790.20 | 4890.90 | 5802.55 | 3804.00 | 5331.05 |
| 1000 | 15623.00 | 7685.90 | 9094.90 | 5791.05 | 8169.05 |
| 1200 | 23465.00 | 11550.80 | 13681.60 | 8594.30 | 12180.35 |
| 1400 | 33648.50 | 16256.50 | 19303.40 | 11827.90 | 17136.30 |
| Geomean | | 1.95204× | 1.66184× | 2.46184× | 1.79323× |

### Short triangle projections, padded FP8 accumulation and single attention

These changes target 8-bit `--approx` on the 114-SM H100.
The first two change arithmetic. The third changes only launch order.

* Fuse the outgoing projection with preparation of the incoming
  pair planes at 385–400 tokens on both models and 200–208 on AF3.
  The short transposed product uses E4M3 weights and half accumulation.
  OpenBind-0 at 200 stayed on the old path after a small slowdown.
  Set `AF3_DISABLE_SMALL_TT8=1` to disable the new sizes.
* Enable cuBLASLt fast accumulation on the 800-wide triangle product
  only when WARP's padded input pitch of 896 is available. Keep the
  BF16 output pitch at 800. Set `AF3_DISABLE_TRI_FAST_800=1` to disable.
* At 1345–1400 tokens launch single attention after both triangle
  products to avoid competing with the first product. Set
  `AF3_DISABLE_LONG_LATE=1` to disable. At 1400 the paired AF3 runs
  improved while OpenBind-0 with three recycles was mixed.

#### Isolated changes versus 5ccf9aae

Each row compares warm runs in alternating order. Times in milliseconds
use the AF3 internal timer with ten recycles and OpenBind-0 wall time
with three. Wins count faster pairs. The 1400 runs preserved all 19
output files for each model.

| Model | Tokens | Parent | Candidate | Wins | Included |
|---|---:|---:|---:|---:|---|
| af3 | 200 | 505.07 | 493.62 | 4/4 | yes |
| af3 | 400 | 1197.00 | 1172.97 | 4/4 | yes |
| af3 | 800 | 3802.00 | 3759.93 | 4/4 | yes |
| af3 | 1400 | 11823.70 | 11683.25 | 2/2 | yes |
| openbind0 | 200 | 373.58 | 374.41 | 3/4 | no |
| openbind0 | 400 | 761.39 | 752.58 | 4/4 | yes |
| openbind0 | 800 | 2085.46 | 2062.76 | 4/4 | yes |
| openbind0 | 1400 | 5638.58 | 5645.78 | 1/2 | yes |

#### Within-chain Cα RMSD in Å

Compare each isolated arithmetic change against stock on the synthetic
benchmark. Fit each 200-residue chain separately over five seeds and
five samples per seed. The seed reference pairs each stock sample
with the same sample index at the next seed, wrapping at five.
The last two columns repeat the fits on residues with stock pLDDT
at least 70. All values are medians. These comparisons measure
agreement and give no evidence about relative chain placement.

| Model | Tokens | Fits | Stock seeds | Stock vs candidate | Seeds ≥70 | Candidate ≥70 |
|---|---:|---:|---:|---:|---:|---:|
| af3 | 200 | 25 | 0.378 | 0.144 | 0.194 | 0.130 |
| af3 | 400 | 50 | 1.393 | 0.456 | 0.221 | 0.205 |
| af3 | 800 | 100 | 1.612 | 1.145 | 0.296 | 0.299 |
| openbind0 | 400 | 50 | 1.410 | 0.485 | 0.226 | 0.182 |
| openbind0 | 800 | 100 | 1.630 | 1.153 | 0.231 | 0.256 |

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 419.21 | 476.02 | 375.92 | 464.83 |
| 400 | 1643.77 | 928.78 | 1083.33 | 749.89 | 1057.14 |
| 600 | 3106.51 | 1683.84 | 1940.55 | 1345.25 | 1810.75 |
| 800 | 5164.52 | 2708.88 | 3148.61 | 2061.79 | 2911.13 |
| 1000 | 7938.60 | 4015.06 | 4687.19 | 2988.85 | 4233.09 |
| 1200 | 11492.65 | 5763.68 | 6746.49 | 4206.29 | 6077.46 |
| 1400 | 16152.59 | 7867.53 | 9329.28 | 5617.03 | 8373.34 |
| Geomean | | 1.87680× | 1.61400× | 2.41590× | 1.73607× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 551.10 | 622.10 | 491.80 | 609.30 |
| 400 | 2683.30 | 1418.40 | 1667.30 | 1157.70 | 1641.90 |
| 600 | 5493.60 | 2829.90 | 3319.95 | 2276.55 | 3099.15 |
| 800 | 9790.20 | 4904.25 | 5799.15 | 3764.35 | 5341.70 |
| 1000 | 15623.00 | 7685.10 | 9091.35 | 5790.80 | 8160.95 |
| 1200 | 23465.00 | 11561.40 | 13669.25 | 8567.35 | 12233.30 |
| 1400 | 33648.50 | 16195.00 | 19304.45 | 11684.45 | 17159.00 |
| Geomean | | 1.95079× | 1.66204× | 2.48996× | 1.79120× |

### Align FP8 triangle inputs and overlap single attention with the grid

On the 114-SM H100, round the input stride to a multiple of 64 bytes
for FP8 triangle planes at odd multiples of 16 starting at 545 tokens.
This follows WARP C194. The logical plane size and BF16 output stride
stay unchanged. The 608-wide plane also uses this layout except on the
OpenBind-0 approximate path. Set `AF3_DISABLE_TRI_PITCH64=1` to opt out.

At 19 and 22 query tiles (1153–1216 and 1345–1400 tokens), launch single
attention after the incoming triangle output. The previous revision
already did this at 22 tiles in 8-bit approximate mode. Set
`AF3_DISABLE_LONG_LATE=1` to restore the earlier launch at both lengths.

The seven-length suite matched all 1,064 output files from the parent.
AF2, AF3 and ESMFold2 passed their regression tests. The eight-seed
ligand checks matched 123 files in each approximate mode.

#### Paired timing checks

Each row reports mean warm milliseconds from two runs per arm. AF3
uses the internal timer with ten recycles. OpenBind-0 uses wall time
with three. The two FP8 lengths test the overlap of both changes on a
build with the same FP8 dispatch. The 16-bit runs use the final build.
All 19 output files matched in each case.

| Model | Tokens | Mode | Parent | Candidate | Wins |
|---|---:|---|---:|---:|---:|
| AF3 | 1168 | 8-bit approx | 8979.60 | 8686.00 | 2/2 |
| AF3 | 1168 | 8-bit | 11425.40 | 11159.55 | 2/2 |
| AF3 | 1200 | 16-bit approx | 12212.95 | 12174.20 | 2/2 |
| AF3 | 1200 | 16-bit | 13683.55 | 13663.35 | 2/2 |
| AF3 | 1360 | 8-bit approx | 12220.70 | 11817.25 | 2/2 |
| AF3 | 1360 | 8-bit | 16093.65 | 15488.75 | 2/2 |
| AF3 | 1400 | 16-bit | 19338.70 | 19304.80 | 2/2 |
| OB0 | 1168 | 8-bit approx | 4668.97 | 4552.62 | 2/2 |
| OB0 | 1168 | 8-bit | 5740.13 | 5614.65 | 2/2 |
| OB0 | 1200 | 16-bit approx | 6087.24 | 6080.64 | 2/2 |
| OB0 | 1200 | 16-bit | 6726.08 | 6730.66 | 0/2 |
| OB0 | 1360 | 8-bit approx | 6103.75 | 5905.75 | 2/2 |
| OB0 | 1360 | 8-bit | 7779.10 | 7566.78 | 2/2 |
| OB0 | 1400 | 16-bit | 9348.26 | 9344.72 | 1/2 |

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 420.12 | 474.75 | 374.84 | 464.09 |
| 400 | 1643.77 | 954.55 | 1085.30 | 748.34 | 1057.02 |
| 600 | 3106.51 | 1682.72 | 1964.56 | 1347.76 | 1823.07 |
| 800 | 5164.52 | 2711.74 | 3152.25 | 2058.83 | 2914.65 |
| 1000 | 7938.60 | 4019.20 | 4673.37 | 2988.95 | 4231.85 |
| 1200 | 11492.65 | 5759.64 | 6749.47 | 4205.04 | 6068.74 |
| 1400 | 16152.59 | 7864.91 | 9325.29 | 5618.91 | 8342.50 |
| Geomean | | 1.86879× | 1.61178× | 2.41743× | 1.73585× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 550.60 | 624.50 | 490.50 | 611.10 |
| 400 | 2683.30 | 1421.00 | 1664.10 | 1157.20 | 1641.10 |
| 600 | 5493.60 | 2827.40 | 3330.05 | 2277.30 | 3099.80 |
| 800 | 9790.20 | 4903.10 | 5814.40 | 3754.30 | 5327.65 |
| 1000 | 15623.00 | 7686.50 | 9090.35 | 5785.40 | 8158.10 |
| 1200 | 23465.00 | 11537.05 | 13637.45 | 8549.80 | 12160.35 |
| 1400 | 33648.50 | 16207.10 | 19304.35 | 11691.10 | 17101.60 |
| Geomean | | 1.95117× | 1.66082× | 2.49275× | 1.79367× |

### Fold AF3 grid projections at the original attention scale

On a 114-SM H100 the AF3 8-bit `--approx` path uses the same
LayerNorm weight transformation as OpenBind-0 for the row and
row-to-column grid projections. The value scale stays at 1/16
for AF3 and 1/32 for OpenBind-0. The incoming triangle product
stays in BF16. Set `AF3_DISABLE_FOLD_GRID=1` to disable this
extension on both models. Rounding the transformed weights to
half changes the arithmetic.

#### Paired AF3 checks

Each worker warmed up once. Each row gives the mean internal
time from two runs per arm in ABBA order with ten recycles,
five samples and 200 diffusion steps. The control used the
previous AF3 dispatch. The candidate used folded projections.
The 19 output files from each arm matched its corresponding
seven-size sweep.

| Tokens | Control ms | Candidate ms | Faster pairs |
|---|---:|---:|---:|
| 400 | 1165.95 | 1156.40 | 2/2 |
| 600 | 2275.90 | 2265.10 | 2/2 |
| 800 | 3760.70 | 3735.40 | 2/2 |
| 1000 | 5795.20 | 5686.55 | 2/2 |
| 1200 | 8538.80 | 8402.20 | 2/2 |
| 1400 | 11679.90 | 11461.75 | 2/2 |

#### Within-chain Cα RMSD in Å

Compare five seeds and five samples per seed on the synthetic
benchmark. Align each 200-residue chain separately. For stock seed
variation, pair each sample with the same sample index at the next
seed and wrap after the fifth. The final two RMSD columns use only
residues with stock pLDDT of at least 70. Report median RMSD and
mean change in Cα pLDDT relative to stock.

| Tokens | Fits | Stock seeds | Stock vs candidate | Seeds ≥70 | Candidate ≥70 | ΔpLDDT |
|---|---:|---:|---:|---:|---:|---:|
| 400 | 50 | 1.393 | 0.581 | 0.221 | 0.222 | -0.098 |
| 600 | 75 | 1.406 | 0.745 | 0.246 | 0.252 | -0.592 |
| 800 | 100 | 1.612 | 1.125 | 0.296 | 0.348 | -0.479 |
| 1000 | 125 | 1.616 | 1.184 | 0.321 | 0.253 | -0.377 |
| 1200 | 150 | 1.944 | 1.738 | 0.375 | 0.391 | +0.263 |
| 1400 | 175 | 1.478 | 1.043 | 0.290 | 0.305 | -0.066 |

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 420.56 | 472.71 | 376.53 | 464.20 |
| 400 | 1643.77 | 928.39 | 1083.78 | 754.13 | 1065.33 |
| 600 | 3106.51 | 1681.71 | 1941.35 | 1346.30 | 1800.14 |
| 800 | 5164.52 | 2708.18 | 3142.05 | 2063.22 | 2882.77 |
| 1000 | 7938.60 | 4021.03 | 4669.92 | 2992.28 | 4232.06 |
| 1200 | 11492.65 | 5759.91 | 6734.74 | 4209.58 | 6055.01 |
| 1400 | 16152.59 | 7856.83 | 9319.94 | 5620.39 | 8360.04 |
| Geomean | | 1.87661× | 1.61739× | 2.41201× | 1.73975× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 549.70 | 625.90 | 497.40 | 609.50 |
| 400 | 2683.30 | 1419.50 | 1663.20 | 1158.10 | 1641.90 |
| 600 | 5493.60 | 2825.95 | 3311.75 | 2263.10 | 3095.60 |
| 800 | 9790.20 | 4891.45 | 5796.45 | 3733.20 | 5329.80 |
| 1000 | 15623.00 | 7686.85 | 9087.75 | 5691.20 | 8158.85 |
| 1200 | 23465.00 | 11539.65 | 13644.60 | 8399.05 | 12162.60 |
| 1400 | 33648.50 | 16212.20 | 19279.45 | 11433.35 | 17094.90 |
| Geomean | | 1.95257× | 1.66271× | 2.51192× | 1.79449× |

### Calibrate FP8 outgoing triangle products on the first pass

On the 114-SM H100 the 8-bit `--approx` path uses the initial BF16
outgoing product to calibrate a power-of-two scale per projection.
Subsequent passes recompute the product and store it as E4M3, with
the normalization epsilon multiplied by the square of the scale.
Incoming products remain BF16. The scale belongs to one fold.
An invalid calibration falls back to BF16. This applies to AF3 at
600–1400 tokens and OpenBind-0 at 800–1400 tokens. Set
`AF3_DISABLE_TT8_PRODUCT=1` to disable it.

The cuBLASLt plan cache separates scaled and ordinary operations.
For each scaled launch, the descriptor takes the current projection's
device scale pointer before submission. A CUDA Graph retains the
pointer for each captured launch.

#### Paired timing and accuracy checks

Times are means of two warm runs per arm in ABBA order. AF3 uses
internal milliseconds for ten recycles. OpenBind-0 uses wall
milliseconds for three recycles. Both use five samples and 200 steps.
A separate diagnostic pass checks the E4M3 ceiling. Its outputs match
the timed runs. The accuracy check fits each 200-residue chain
independently for five samples at each of five seeds. The table gives
median Cα RMSD in Å against stock, with consecutive stock seeds as the
control, and the mean change in Cα pLDDT relative to stock.

| Model | Tokens | Previous ms | New ms | Wins | Stock seeds | Candidate | ΔpLDDT |
|---|---:|---:|---:|---:|---:|---:|---:|
| AF3 | 600 | 2259.95 | 2241.30 | 2/2 | 1.406 | 0.932 | -0.426 |
| AF3 | 800 | 3744.20 | 3705.65 | 2/2 | 1.612 | 1.257 | -0.617 |
| AF3 | 1000 | 5679.60 | 5640.15 | 2/2 | 1.616 | 1.442 | -0.243 |
| AF3 | 1200 | 8395.60 | 8346.30 | 2/2 | 1.944 | 1.427 | +0.454 |
| AF3 | 1400 | 11454.45 | 11390.75 | 2/2 | 1.478 | 0.887 | +0.116 |
| OB0 | 800 | 2067.09 | 2055.12 | 2/2 | 1.630 | 1.210 | -0.176 |
| OB0 | 1000 | 2987.95 | 2977.04 | 2/2 | 1.420 | 0.702 | +0.063 |
| OB0 | 1200 | 4185.00 | 4173.33 | 2/2 | 1.406 | 0.968 | -0.114 |
| OB0 | 1400 | 5606.18 | 5594.26 | 2/2 | 1.497 | 0.909 | +0.310 |

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 417.11 | 475.43 | 376.85 | 472.63 |
| 400 | 1643.77 | 929.92 | 1076.57 | 753.42 | 1058.93 |
| 600 | 3106.51 | 1681.11 | 1942.62 | 1350.64 | 1824.75 |
| 800 | 5164.52 | 2707.87 | 3138.31 | 2060.87 | 2854.33 |
| 1000 | 7938.60 | 4009.70 | 4668.51 | 2973.47 | 4223.48 |
| 1200 | 11492.65 | 5754.57 | 6738.93 | 4198.47 | 6072.37 |
| 1400 | 16152.59 | 7860.06 | 9307.86 | 5588.79 | 8338.59 |
| Geomean | | 1.87939× | 1.61795× | 2.41635× | 1.73630× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 547.60 | 622.30 | 495.90 | 611.80 |
| 400 | 2683.30 | 1418.00 | 1660.80 | 1154.60 | 1642.60 |
| 600 | 5493.60 | 2816.45 | 3322.15 | 2243.30 | 3093.60 |
| 800 | 9790.20 | 4886.95 | 5791.60 | 3706.40 | 5329.85 |
| 1000 | 15623.00 | 7681.95 | 9068.35 | 5638.50 | 8181.15 |
| 1200 | 23465.00 | 11509.00 | 13631.95 | 8357.25 | 12170.25 |
| 1400 | 33648.50 | 16170.85 | 19270.60 | 11377.55 | 17104.15 |
| Geomean | | 1.95676× | 1.66471× | 2.52676× | 1.79258× |

### Five-sample atom attention with FP16 accumulators

Adapted from NEON b935cced. The paired kernel uses FP16 accumulation
for both matrix products and a packed half softmax. On the 114-SM H100
this requires `--approx`, five samples and compatible atom windows.
The tested range is 200–1400 tokens in steps of 200. The selector
starts at 193 tokens for AF3 and 16-bit OpenBind-0, and 384 tokens
for 8-bit OpenBind-0. Set `AF3_DISABLE_ATOM_HALF_PAIR=1` for the
previous arithmetic.

#### OpenBind-0 timing variation

The seven-size wall-time speedup in 16-bit `--approx` fell from
1.73630× to 1.72541×. To check the short runs, alternate the old
and new paths in the same binary after warmup. The paired repeats
below use three recycles, five samples and 200 steps. They are
separate from the seven-size numbers. Positive differences mean
the new path was faster.

| Tokens | Diffusion wins | Median diffusion saved (ms) | Wall wins | Median wall saved (ms) | Mean wall saved (ms) |
|---|---:|---:|---:|---:|---:|
| 200 | 22/24 | 2.05 | 22/24 | 3.15 | 3.19 |
| 400 | 16/16 | 3.30 | 13/16 | 1.71 | −2.70 |
| 800 | 12/12 | 5.40 | 12/12 | 6.81 | 7.45 |

The largest wall-time loss at 400 tokens was 68.15 ms. The
seven-size comparison retains the original measurements.

#### Within-chain checks on synthetic repeats

Each 200-residue chain is aligned independently, with five samples
at each of five seeds. The table gives median Cα RMSD in Å against
stock with consecutive stock seeds as the control. The ≥70 columns
refit residues with stock Cα pLDDT ≥70 for each chain. These comparisons
measure variation in predictions. Experimental accuracy and relative
positions between chains are outside the scope of this test.

| Model | Bits | Tokens | Stock seeds | Candidate | Stock seeds ≥70 | Candidate ≥70 | Mean ΔpLDDT |
|---|---:|---:|---:|---:|---:|---:|---:|
| AF3 | 8 | 200 | 0.378 | 0.143 | 0.194 | 0.133 | -0.212 |
| AF3 | 8 | 400 | 1.393 | 0.529 | 0.221 | 0.205 | -0.061 |
| AF3 | 8 | 600 | 1.406 | 1.035 | 0.246 | 0.243 | -0.313 |
| AF3 | 8 | 800 | 1.612 | 1.181 | 0.296 | 0.356 | -0.623 |
| AF3 | 8 | 1000 | 1.616 | 1.107 | 0.321 | 0.284 | -0.140 |
| AF3 | 8 | 1200 | 1.944 | 1.550 | 0.375 | 0.361 | +0.174 |
| AF3 | 8 | 1400 | 1.478 | 1.218 | 0.290 | 0.342 | +0.144 |
| AF3 | 16 | 200 | 0.378 | 0.016 | 0.194 | 0.014 | -0.004 |
| AF3 | 16 | 400 | 1.393 | 0.065 | 0.221 | 0.027 | +0.054 |
| AF3 | 16 | 600 | 1.406 | 0.307 | 0.246 | 0.083 | +0.114 |
| AF3 | 16 | 800 | 1.612 | 1.452 | 0.296 | 0.252 | +0.383 |
| AF3 | 16 | 1000 | 1.616 | 1.011 | 0.321 | 0.135 | +0.141 |
| AF3 | 16 | 1200 | 1.944 | 1.472 | 0.375 | 0.316 | -0.026 |
| AF3 | 16 | 1400 | 1.478 | 1.012 | 0.290 | 0.208 | +0.163 |
| OB0 | 8 | 200 | 0.441 | 0.080 | 0.245 | 0.061 | +0.342 |
| OB0 | 8 | 400 | 1.410 | 0.312 | 0.226 | 0.166 | +0.198 |
| OB0 | 8 | 600 | 1.228 | 0.460 | 0.221 | 0.201 | +0.279 |
| OB0 | 8 | 800 | 1.630 | 1.390 | 0.231 | 0.282 | -0.120 |
| OB0 | 8 | 1000 | 1.420 | 0.842 | 0.200 | 0.227 | +0.063 |
| OB0 | 8 | 1200 | 1.406 | 1.030 | 0.270 | 0.318 | -0.076 |
| OB0 | 8 | 1400 | 1.497 | 0.929 | 0.232 | 0.299 | +0.396 |
| OB0 | 16 | 200 | 0.441 | 0.020 | 0.245 | 0.016 | +0.005 |
| OB0 | 16 | 400 | 1.410 | 0.037 | 0.226 | 0.018 | -0.010 |
| OB0 | 16 | 600 | 1.228 | 0.116 | 0.221 | 0.042 | +0.088 |
| OB0 | 16 | 800 | 1.630 | 0.173 | 0.231 | 0.042 | +0.260 |
| OB0 | 16 | 1000 | 1.420 | 0.234 | 0.200 | 0.043 | +0.208 |
| OB0 | 16 | 1200 | 1.406 | 0.585 | 0.270 | 0.068 | +0.339 |
| OB0 | 16 | 1400 | 1.497 | 0.648 | 0.232 | 0.108 | +0.165 |

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 420.26 | 475.83 | 378.04 | 486.14 |
| 400 | 1643.77 | 929.97 | 1079.39 | 753.25 | 1077.72 |
| 600 | 3106.51 | 1675.10 | 1938.41 | 1340.87 | 1812.49 |
| 800 | 5164.52 | 2702.95 | 3141.22 | 2042.71 | 2879.88 |
| 1000 | 7938.60 | 3980.03 | 4663.56 | 2968.19 | 4225.57 |
| 1200 | 11492.65 | 5740.36 | 6721.80 | 4188.99 | 6052.53 |
| 1400 | 16152.59 | 7876.68 | 9313.57 | 5603.74 | 8329.29 |
| Geomean | | 1.88090× | 1.61813× | 2.42138× | 1.72541× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 548.60 | 620.20 | 491.40 | 606.20 |
| 400 | 2683.30 | 1417.10 | 1657.60 | 1148.30 | 1639.90 |
| 600 | 5493.60 | 2820.75 | 3326.40 | 2233.20 | 3082.75 |
| 800 | 9790.20 | 4899.20 | 5812.95 | 3686.60 | 5338.35 |
| 1000 | 15623.00 | 7689.05 | 9079.20 | 5609.85 | 8127.50 |
| 1200 | 23465.00 | 11514.45 | 13641.60 | 8308.85 | 12154.15 |
| 1400 | 33648.50 | 16177.85 | 19282.65 | 11379.55 | 17112.60 |
| Geomean | | 1.95479× | 1.66419× | 2.53949× | 1.79775× |

### Template embedding and paired attention

For one live template pass, the query projection writes directly into
the activation. With no geometry or template feature bias, the packed
paths add the row and column projections as they convert to BF16.
The addition order is query + (row + column). On exit, one warp
per token pair computes LayerNorm, repeat weighting, scaling and
ReLU. The padded layout reads the first 64 elements of each 128-wide
BF16 row before overwriting it with 64 floats. The final projection
still uses FP32 input. Set `AF3_DISABLE_TEMPLATE_ENTRY=1` or
`AF3_DISABLE_TEMPLATE_EXIT=1` to isolate these changes.

The 16-bit `--approx` path uses native 64-channel BF16 template blocks
adapted from WARP 5254dfd9. Set `AF3_TMPL64=0` for the previous stack.
The 8-bit approximate path retains the padded implementation.
The one-pass optimizations follow WARP 8832b630 and the FP32 exit
in WARP 5254dfd9. The 114-SM H100 selector uses paired D16 attention
starting at 193 tokens by default and 257 with `--approx`.
Both use packed hardware exponentials.

At 261 tokens, traces across AF3 and OpenBind-0 in all four modes
confirmed that two live slots (one with geometry and one empty)
bypass both fusions. A single slot with geometry runs only the exit
fusion. An empty slot alone runs the exit fusion in all modes and
the entry fusion with `--approx`. All 19 outputs matched the control
with the same template input in each of the 24 comparisons.

#### Within-chain checks on synthetic repeats

Each 200-residue chain is aligned independently, with five samples
at each of five seeds. The table gives median Cα RMSD in Å against
stock with consecutive stock seeds as the control. The ≥70 columns
refit residues with stock Cα pLDDT ≥70 for each chain. These comparisons
measure variation in predictions. Experimental accuracy and relative
positions between chains are outside the scope of this test.

| Model | Bits | Tokens | Stock seeds | Candidate | Stock seeds ≥70 | Candidate ≥70 | Mean ΔpLDDT |
|---|---:|---:|---:|---:|---:|---:|---:|
| AF3 | 8 | 200 | 0.378 | 0.143 | 0.194 | 0.133 | -0.212 |
| AF3 | 8 | 400 | 1.393 | 0.529 | 0.221 | 0.205 | -0.061 |
| AF3 | 8 | 600 | 1.406 | 1.035 | 0.246 | 0.243 | -0.313 |
| AF3 | 8 | 800 | 1.612 | 1.181 | 0.296 | 0.356 | -0.623 |
| AF3 | 8 | 1000 | 1.616 | 1.107 | 0.321 | 0.284 | -0.140 |
| AF3 | 8 | 1200 | 1.944 | 1.550 | 0.375 | 0.361 | +0.174 |
| AF3 | 8 | 1400 | 1.478 | 1.218 | 0.290 | 0.342 | +0.144 |
| AF3 | 16 | 200 | 0.378 | 0.016 | 0.194 | 0.015 | +0.006 |
| AF3 | 16 | 400 | 1.393 | 0.052 | 0.221 | 0.024 | +0.010 |
| AF3 | 16 | 600 | 1.406 | 0.310 | 0.246 | 0.099 | +0.077 |
| AF3 | 16 | 800 | 1.612 | 1.326 | 0.296 | 0.242 | +0.253 |
| AF3 | 16 | 1000 | 1.616 | 0.769 | 0.321 | 0.148 | +0.168 |
| AF3 | 16 | 1200 | 1.944 | 1.540 | 0.375 | 0.262 | +0.282 |
| AF3 | 16 | 1400 | 1.478 | 1.252 | 0.290 | 0.222 | +0.259 |
| OB0 | 8 | 200 | 0.441 | 0.080 | 0.245 | 0.061 | +0.342 |
| OB0 | 8 | 400 | 1.410 | 0.312 | 0.226 | 0.166 | +0.198 |
| OB0 | 8 | 600 | 1.228 | 0.460 | 0.221 | 0.201 | +0.279 |
| OB0 | 8 | 800 | 1.630 | 1.390 | 0.231 | 0.282 | -0.120 |
| OB0 | 8 | 1000 | 1.420 | 0.842 | 0.200 | 0.227 | +0.063 |
| OB0 | 8 | 1200 | 1.406 | 1.030 | 0.270 | 0.318 | -0.076 |
| OB0 | 8 | 1400 | 1.497 | 0.929 | 0.232 | 0.299 | +0.396 |
| OB0 | 16 | 200 | 0.441 | 0.017 | 0.245 | 0.016 | +0.011 |
| OB0 | 16 | 400 | 1.410 | 0.033 | 0.226 | 0.018 | -0.017 |
| OB0 | 16 | 600 | 1.228 | 0.132 | 0.221 | 0.031 | +0.104 |
| OB0 | 16 | 800 | 1.630 | 0.301 | 0.231 | 0.039 | +0.132 |
| OB0 | 16 | 1000 | 1.420 | 0.365 | 0.200 | 0.046 | +0.239 |
| OB0 | 16 | 1200 | 1.406 | 0.566 | 0.270 | 0.071 | +0.141 |
| OB0 | 16 | 1400 | 1.497 | 0.596 | 0.232 | 0.097 | +0.089 |

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 419.45 | 471.90 | 376.84 | 458.28 |
| 400 | 1643.77 | 926.19 | 1078.60 | 749.03 | 1045.90 |
| 600 | 3106.51 | 1679.41 | 1935.53 | 1336.58 | 1793.50 |
| 800 | 5164.52 | 2706.09 | 3137.34 | 2050.04 | 2860.32 |
| 1000 | 7938.60 | 4021.98 | 4663.47 | 2969.93 | 4191.47 |
| 1200 | 11492.65 | 5747.95 | 6724.76 | 4181.97 | 6001.60 |
| 1400 | 16152.59 | 7853.83 | 9325.14 | 5587.71 | 8244.07 |
| Geomean | | 1.87912× | 1.62047× | 2.42566× | 1.75855× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 545.30 | 621.40 | 489.50 | 605.20 |
| 400 | 2683.30 | 1413.80 | 1656.10 | 1149.80 | 1618.60 |
| 600 | 5493.60 | 2834.90 | 3311.15 | 2230.80 | 3048.15 |
| 800 | 9790.20 | 4889.35 | 5793.45 | 3690.45 | 5255.80 |
| 1000 | 15623.00 | 7667.10 | 9073.75 | 5616.25 | 8065.25 |
| 1200 | 23465.00 | 11521.05 | 13622.80 | 8312.75 | 11977.30 |
| 1400 | 33648.50 | 16190.30 | 19251.15 | 11362.10 | 16927.55 |
| Geomean | | 1.95672× | 1.66670× | 2.54041× | 1.81707× |

### Five-sample atom projections and confidence memory traffic

The FP8 `--approx` atom path adapts NEON 526e335b for five samples
on a 114-SM H100. It packs weights once, scales each activation row
and preserves the FP32 residual state. The projection kernels require
a multiple of 32 atom rows per sample and at least 19,950 rows across
the five samples. The QKV path also requires aligned output buffers.
Set `AF3_DISABLE_ATOM_E8=1` to restore the previous path, or use
`AF3_DISABLE_ATOM_E8_FFN=1` and `AF3_DISABLE_ATOM_E8_QKV=1` separately.

Each warp reads four or eight consecutive rows. The last half tile
contains 32 rows, so one bounds check covers the entire warp. After
the final barrier, each QKV warp writes 16 rows or exits. A standalone
H100 test covering six partial tile sizes and six sets of inputs per
size produced byte-identical results for both kernels against the
same FP8 reduction with individual row checks.

For default FP8 at 1,920 to 2,016 padded rows, the token down
projection uses 112-row tiles and four shared memory stages. Two
alternating fragments allow the FP32 addition for one 128-channel
panel to overlap the next matrix multiply. Set
`AF3_DISABLE_EXACT_DOWN=1` to compare with the library path.

The confidence head reads the BF16 trunk pair directly when adding
features and can normalize BF16 rows for the PAE projection without
an intermediate FP32 copy. Set `AF3_DISABLE_CONF_DIRECT=1` to disable
both changes. The BF16 template product maps also bound their reads
to the logical token count while preserving the padded pitch, following
WARP 16670399.

#### Within-chain checks on synthetic repeats

Each 200-residue chain is aligned independently, with five samples
at each of five seeds. The table gives median Cα RMSD in Å against
stock with consecutive stock seeds as the control. The ≥70 columns
refit residues with stock Cα pLDDT ≥70 for each chain. These comparisons
measure variation in predictions. Experimental accuracy and relative
positions between chains are outside the scope of this test.

| Model | Bits | Tokens | Stock seeds | Candidate | Stock seeds ≥70 | Candidate ≥70 | Mean ΔpLDDT |
|---|---:|---:|---:|---:|---:|---:|---:|
| AF3 | 8 | 200 | 0.378 | 0.143 | 0.194 | 0.133 | -0.212 |
| AF3 | 8 | 400 | 1.393 | 0.529 | 0.221 | 0.205 | -0.061 |
| AF3 | 8 | 600 | 1.406 | 1.065 | 0.246 | 0.247 | -0.376 |
| AF3 | 8 | 800 | 1.612 | 1.096 | 0.296 | 0.346 | -0.410 |
| AF3 | 8 | 1000 | 1.616 | 1.188 | 0.321 | 0.287 | -0.257 |
| AF3 | 8 | 1200 | 1.944 | 1.588 | 0.375 | 0.341 | +0.544 |
| AF3 | 8 | 1400 | 1.478 | 1.033 | 0.290 | 0.329 | +0.220 |
| AF3 | 16 | 200 | 0.378 | 0.016 | 0.194 | 0.015 | +0.006 |
| AF3 | 16 | 400 | 1.393 | 0.052 | 0.221 | 0.024 | +0.010 |
| AF3 | 16 | 600 | 1.406 | 0.310 | 0.246 | 0.099 | +0.077 |
| AF3 | 16 | 800 | 1.612 | 1.326 | 0.296 | 0.242 | +0.253 |
| AF3 | 16 | 1000 | 1.616 | 0.769 | 0.321 | 0.148 | +0.168 |
| AF3 | 16 | 1200 | 1.944 | 1.540 | 0.375 | 0.262 | +0.282 |
| AF3 | 16 | 1400 | 1.478 | 1.252 | 0.290 | 0.222 | +0.259 |
| OB0 | 8 | 200 | 0.441 | 0.080 | 0.245 | 0.061 | +0.342 |
| OB0 | 8 | 400 | 1.410 | 0.312 | 0.226 | 0.166 | +0.198 |
| OB0 | 8 | 600 | 1.228 | 0.682 | 0.221 | 0.219 | +0.191 |
| OB0 | 8 | 800 | 1.630 | 1.195 | 0.231 | 0.293 | -0.115 |
| OB0 | 8 | 1000 | 1.420 | 0.799 | 0.200 | 0.238 | +0.106 |
| OB0 | 8 | 1200 | 1.406 | 0.996 | 0.270 | 0.302 | -0.087 |
| OB0 | 8 | 1400 | 1.497 | 1.010 | 0.232 | 0.291 | +0.419 |
| OB0 | 16 | 200 | 0.441 | 0.017 | 0.245 | 0.016 | +0.011 |
| OB0 | 16 | 400 | 1.410 | 0.033 | 0.226 | 0.018 | -0.017 |
| OB0 | 16 | 600 | 1.228 | 0.132 | 0.221 | 0.031 | +0.104 |
| OB0 | 16 | 800 | 1.630 | 0.301 | 0.231 | 0.039 | +0.132 |
| OB0 | 16 | 1000 | 1.420 | 0.365 | 0.200 | 0.046 | +0.239 |
| OB0 | 16 | 1200 | 1.406 | 0.566 | 0.270 | 0.071 | +0.141 |
| OB0 | 16 | 1400 | 1.497 | 0.596 | 0.232 | 0.097 | +0.089 |

#### OB0 wall time with three recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 682.40 | 418.21 | 475.73 | 377.17 | 458.39 |
| 400 | 1643.77 | 914.21 | 1079.30 | 750.70 | 1046.32 |
| 600 | 3106.51 | 1679.80 | 1934.70 | 1336.37 | 1796.11 |
| 800 | 5164.52 | 2709.09 | 3140.08 | 2034.95 | 2847.58 |
| 1000 | 7938.60 | 4009.81 | 4668.98 | 2939.94 | 4181.75 |
| 1200 | 11492.65 | 5742.32 | 6725.84 | 4156.35 | 5981.66 |
| 1400 | 16152.59 | 7841.38 | 9308.52 | 5546.19 | 8261.78 |
| Geomean | | 1.88456× | 1.61845× | 2.43546× | 1.76003× |

#### AF3 internal time with ten recycles in milliseconds

| Tokens | Stock | 8-bit | 16-bit | Approx 8-bit | Approx 16-bit |
|---|---:|---:|---:|---:|---:|
| 200 | 942.80 | 547.70 | 624.70 | 489.60 | 603.90 |
| 400 | 2683.30 | 1407.60 | 1659.50 | 1151.60 | 1616.20 |
| 600 | 5493.60 | 2811.45 | 3318.95 | 2225.10 | 3055.05 |
| 800 | 9790.20 | 4888.00 | 5780.50 | 3684.95 | 5248.90 |
| 1000 | 15623.00 | 7674.80 | 9060.20 | 5578.45 | 8048.75 |
| 1200 | 23465.00 | 11510.15 | 13628.10 | 8281.15 | 11989.15 |
| 1400 | 33648.50 | 16168.70 | 19246.05 | 11295.95 | 16916.60 |
| Geomean | | 1.95948× | 1.66525× | 2.54720× | 1.81821× |

# Fast kernel comparisons on Hopper

The first version is in H100A commit `9f0ded6e`. For just the runner,
copy `tri90.py`, `tri90.cpp`, `board_energy.cuh` and `tri90_check.cu`
from `dev/probes` into the same directory in your checkout. Run from the repo root with nvcc
on PATH. The probe targets sm_90a and the CUDA driver API.

1. Edit a device function in the production header. Leave the baseline
   committed. Use `input` for the BF16 triangle projection, `input8`
   for the split FP8 projection (522 and 783), `input8-unsplit` for the
   261-token FP8 projection, or `fusion` for FP16 output plus transition.
   Use `fusion-full` for the FP16 variant with ordinary tiles, including
   multiples of 16. The `fusion` probe instantiates the right-edge kernel.
   Both read the weight box width from each revision of triOutTrans16
   and use the same device weights for both tensor maps.
   Use `out-in8` for the fused outgoing and incoming triangles with a
   16-column right edge. Output 0 is the updated pair, output 1 the
   incoming planes including padding. This tests both transposed strides.
   Use `fusion8` for the FP8 output plus transition on lengths with
   a direct 16-column right edge, such as 261, 522 and 783.
   For Chai-1 FP16 grid projections use `grid` for rows or `grid-t` for
   columns. Both variants require the reference to contain gin256F16K.
   For AF3 pair transitions use `transition` for the standalone SwiGLU
   and `transition-gated` for the column attention gate, output projection
   and SwiGLU together. Both use a BF16 residual and FP16 weights.
   The probe generates signed, nonconstant inputs and weights and restores
   the same residual before each timed batch and each single-launch check.
   The fused probe omits optional biases. It forces the available packed
   specialization for 1–16 or 17–32 columns left in the final tile, even
   when host dispatch would skip fusion or packing. The printed bounds
   and tile counts use the candidate geometry. Add `--linear-ln` when
   both revisions have the packed specialization that matches the
   standalone transition’s 16-lane LayerNorm. For example, run
   `python3 dev/probes/tri90.py transition-gated --linear-ln --against HEAD --lengths 261 522 --check`.
   Without that flag the fused probe uses four lanes per row.
   Set `GOUT_CHUNK=17,131`
   to test 131 columns starting at column 17 and compare the entire pair,
   including the columns outside this range. Without it, one chunk
   covers the whole square. For example, run
   `GOUT_CHUNK=17,131 python3 dev/probes/tri90.py transition-gated --against eedaa2c9 --lengths 390 600 783 --check`.
   For 256-channel pair transitions use `transition-chai` (512 hidden,
   separate residual, fast math) or `transition-ef2` (1024 hidden,
   in-place, ordinary math). Both test half weights with a BF16 pair.
   The probe checks the 114-SM residual TMA launch in each revision.
   Compare to a checkout from before the launch change with
   `python3 dev/probes/tri90.py transition-chai --against fe1ae679 --lengths 261 522 783 --check`.
   To compare the fused row output and column input directly with
   an earlier version of `goutggin90.cuh`, run
   `GG_REF=HEAD bash dev/probes/toutgin90.sh --bridge 261 522 783`.
   Both kernels use the current helpers. Omit `GG_REF` to compare against
   separate kernels. Add `PROBE_SWAP=1` for swapped bias indices.
   For the product-to-grid handoff, compare two versions of `tout90.cuh`
   with `TOUT_REF=HEAD bash dev/probes/toutgin90.sh 261 522 783`.
   Both arms must take the fused path. Without `TOUT_REF` the default
   mode uses separate product and grid kernels as the control.
   For standalone grid output, use `grid-out`. It accepts lengths from
   64 through 1400 and uses a transposed pair map, matching the column
   case of `gout90K`. For example, run
   `python3 dev/probes/tri90.py grid-out --against HEAD --lengths 68 261 522 --check`.
   The printed HBM estimate assumes a cold cache. Repeated launches with
   both tensors fitting in L2 can beat that estimate.
2. Run the comparison on an idle GPU. With a busy GPU, compile first
   using the second command and run the first when the card is free.

```sh
python3 dev/probes/tri90.py out-in8 --against HEAD --lengths 261 522 783 --check
python3 dev/probes/tri90.py fusion --against HEAD --lengths 261 522 783 --check
python3 dev/probes/tri90.py fusion-full --against HEAD --lengths 288 512 768 1044 --check
python3 dev/probes/tri90.py fusion --against HEAD --build-only
python3 dev/probes/tri90.py grid-t --against HEAD --lengths 512 522 --check
```

3. Read the reference time first, then the candidate time and their
   ratio. Above 1 means faster. Check register spills in the build
   output. Repeat a comparison before trusting a small difference.
   An unchanged input kernel at 522 measured 0.999× against itself.
4. For a change intended to be exact, add `--check`. After timing it
   compares all output bytes from a fresh launch of each module with
   identical synthetic inputs. A mismatch reports the output index and
   byte offset and exits with status 1. This requires extra GPU memory
   for one output snapshot. The grid outputs are bias then projection.
5. Keep building and measuring just the changed specialization until
   it merits a whole-fold test. Confirm with real inputs at the protocol
   settings and check outputs and gates before shipping.

`--against` also accepts a git revision or another worktree. Use
`--root /path/to/candidate` to test an uncommitted candidate elsewhere.
Both sources must have compatible parameter structs. After warmup, the
runner alternates order over ten groups of eight launches per variant
using CUDA events. It reports the median per launch. In-place inputs
are restored before each group.

For a sustained comparison, set `TRI90_SOAK_MS=4000`. Each length
warms up for at least four seconds of CUDA event time, summed across
both variants, before the ten measured groups. This excludes builds
and input resets. Unset the variable for the usual single warmup
group. Check clocks and power separately on a full fold since a
single kernel can draw a different amount of power.

```sh
TRI90_SOAK_MS=4000 python3 dev/probes/tri90.py flash16 --against HEAD --lengths 768 --check
```

## Porting the workflow

* In `sources()`, extract the device helpers and kernel from production
  headers by name. Add one explicit instantiation to `TARGETS`. Build
  one cubin with nvcc and export the launch parameters through `config`.
* In the C++ driver, mirror production buffer sizes, strides, swizzles,
  grid and launch arguments. The runner bypasses dispatch. Update it
  when changing layouts. Copy the model's math flags too.
* The runner compiles separately with g++. Cache keys include source,
  flags and compiler versions. Clear `$XDG_CACHE_HOME/localfold/tri90`
  (default `~/.cache/localfold/tri90`) after changing toolkit headers
  in place. A device-only edit should leave the host executable cached.
* Recalibrate the hardware floors and tile counts for your GPU.
  The current constants are for the 114-SM H100 PCIe. On A100 and
  RTX PRO 6000, use native kernels and architecture flags. The CUDA
  driver and cache pattern transfer. See also RTX PRO 6000 commit
  `3587e2b3` for a flash8 probe with an output checksum.

On H100A, a fusion edit compiled in 1.53 s. The two-length comparison
took 3.05 s including compilation and 1.50 s cached. A separate
Chai-1 pilot using the same workflow compiled the 16-bit grid projection
in 0.83 s. Synthetic input timing can be optimistic. The probe alone
does not establish model accuracy or end-to-end speedup.

## Short grid attention on H100 PCIe

For 257–320, 385–448 and 513–576 tokens on 114 SMs, the
ungated grid pairs adjacent query tiles and uses four rows on
the last one. This mixed schedule launches 112 blocks. The
printed block count and traffic estimates describe the candidate.
Use `flash16` for any of these lengths in half. With E4M3 Q/K,
use `flash8` for 1–16 live keys in the last tile, or `flash8-full`
for 17–64. Add `--short-grid` to those E4M3 probes below 513.
For example, 424 tokens have 40 live keys in the final tile.
The mixed kernel uses a 48-key product there. The flash8-full
reference at 0a86c842 uses 64.

For 769–784 tokens, `flash8` and `flash16` select the dedicated
thirteenth slot when present. The half path transfers the last
16 K/V rows together using the spare gate descriptor. The reference
can still use that descriptor to transfer Q.

```sh
export FLASH_VARY=1 FLASH_QBIAS=1 FLASH_STRESS=1
python3 dev/probes/tri90.py flash8 --against 448f9cbb --lengths 769 783 784 --check --check-repeats 1024
python3 dev/probes/tri90.py flash16 --against 448f9cbb --lengths 769 783 784 --check --check-repeats 1024 --short-batches
```

At 785–832 tokens, `flash8-full` checks each revision for the
dedicated final slot. These queries use the full-size K/V transfer
with 32, 48 or 64 keys in the last product. To exercise the minimum
row count for this dispatch, repeat with `--grid-rows 96`.

```sh
export FLASH_VARY=1 FLASH_QBIAS=1
for stress in 0 1; do
  FLASH_STRESS=$stress flock /tmp/cf-lock python3 dev/probes/tri90.py flash8-full --against 7c8ad146 --lengths 785 800 801 816 817 832 --check --check-repeats 1024
done
```

For the half path at 785–832, `flash16` uses the four-row K/V
descriptor when the kernel wraps its last tile to slot zero.
The preceding layout reads separate K and V from the Q map.

```sh
export FLASH_VARY=1 FLASH_QBIAS=1
for stress in 0 1; do
  FLASH_STRESS=$stress flock /tmp/cf-lock python3 dev/probes/tri90.py flash16 --against 9fc9478c --short-batches --lengths 785 800 801 816 817 832 --check --check-repeats 1024
done
```

`--check-repeats N` compares each output against the first reference
snapshot before timing. A single check uses the CPU. With N > 1
the first candidate still gets a CPU comparison, then a separately
cached GPU kernel compares every byte of both arms to the snapshot.
It returns the first differing offset in each buffer. A 128-repeat
783-token flash8 command took 7.20/7.17 s with CPU transfers and
1.22/1.22 s with the GPU comparison on the same cached binaries.
This speeds up verification only. The reported event times exclude it.

At 641–688 tokens only the E4M3 path also pairs queries. The
probe selects the two-stage kernel automatically when present in
the tested revision. Use the same command with a reference from
before the change to check the dispatch boundaries.

```sh
FLASH_VARY=1 FLASH_STRESS=1 python3 dev/probes/tri90.py flash8 --against b4b5120b --lengths 641 656 --check
FLASH_VARY=1 FLASH_STRESS=1 python3 dev/probes/tri90.py flash8-full --against b4b5120b --lengths 657 672 673 688 689 --check
```

At 593–624 tokens in half and E4M3, the ten-tile schedule
retains the original 110 blocks and rounds the final key count
up to a multiple of 16. At 721–832 in E4M3 the balanced schedule
uses all 114 SMs and accepts partial chunks of at least 96 rows.
Use `--grid-rows` to change the number of rows
while keeping all keys, queries and bias planes. At 783 the
524,288-pair budget yields 669 rows followed by 114. Benchmark
the two separately. The printed block count and traffic floors
apply to the candidate, even when the reference uses fewer SMs.

```sh
for rows in 669 114; do
  FLASH_VARY=1 FLASH_STRESS=1 python3 dev/probes/tri90.py flash8 --against 4fcf5ac2 --lengths 783 --grid-rows "$rows" --check
done
```

For streamed attention above 960, the probe selects each revision's
query count independently. Two queries use two rows. A single
query uses four rows. The paired half kernel uses a separate TMA
map and specializes on the exact number of tiles. The L2 estimate
uses the candidate geometry. Compare byte results with a full grid
and with identical 373-row chunks on both sides to cover odd tails.

```sh
export FLASH_VARY=1 FLASH_QBIAS=1 TRI90_SOAK_MS=150
for kernel in flash16 flash-stream; do
  flock /tmp/cf-lock python3 dev/probes/tri90.py "$kernel" --against 966e2dd1 --lengths 1000 1105 1249 1377 1400 --check --check-repeats 3
  flock /tmp/cf-lock python3 dev/probes/tri90.py "$kernel" --against 966e2dd1 --lengths 1105 1120 1249 1280 1377 1392 --slice-rows 373 --both-sliced --check --check-repeats 16
done
```

Above 832 tokens the four-head `flash16` and `flash-stream`
probes report each revision's physical bias stride in half elements.
The driver copies the live columns of each row so that the rising
bias pattern stays identical when padding changes.

```sh
export FLASH_VARY=1 FLASH_QBIAS=1 TRI90_SOAK_MS=100
for kernel in flash16 flash-stream; do
  FLASH_STRESS=1 flock /tmp/cf-lock python3 dev/probes/tri90.py "$kernel" --against 8d9bb074 --lengths 897 1000 1044 1200 1377 1400 --check --check-repeats 3
done
```

For streamed grids above 1024 tokens, compare one full attention
launch with a sequence of launches over disjoint rows. Both arms
keep the full QKV and output allocations. The candidate splits
only the attention work. Select a multiple of four from 64 to n
to keep the same number of four-row groups. Use the same revision
on both sides to isolate scheduling. Compare both ordinary and
rising bias. The launch floor counts all candidate launches.

```sh
for stress in 0 1; do
  for kernel in flash-stream flash16; do
    FLASH_VARY=1 FLASH_STRESS=$stress TRI90_SOAK_MS=300 python3 dev/probes/tri90.py "$kernel" --against HEAD --lengths 1305 --slice-rows 400 --check
  done
done
```

Set FLASH_VARY=1 to vary Q/K/V on these ungated paths.
For `flash16`, FLASH_QBIAS=1 adds a nonuniform float query bias
across heads and channels before scaling.
FLASH_STRESS=1 supplies rising bias to force repeated softmax
rescaling. Set it to 0 for ordinary inputs. The separate
`flash8-gated` probe requires 1–16 live keys in the final tile.
With --short-grid it uses eight bias slots and four stages.

```sh
python3 dev/probes/tri90.py flash8-gated --short-grid --against HEAD --lengths 261 390 --check
FLASH_VARY=1 FLASH_STRESS=1 python3 dev/probes/tri90.py flash8 --short-grid --against HEAD --lengths 261 390 --check
FLASH_VARY=1 python3 dev/probes/tri90.py flash8-full --short-grid --against 0a86c842 --lengths 280 424 --check
FLASH_VARY=1 python3 dev/probes/tri90.py flash8 --against HEAD --lengths 522 --check
FLASH_VARY=1 python3 dev/probes/tri90.py flash8-full --against 0a86c842 --lengths 529 576 600 812 --check
FLASH_VARY=1 python3 dev/probes/tri90.py flash16 --against 0a86c842 --lengths 261 280 390 424 522 576 --check
FLASH_VARY=1 FLASH_QBIAS=1 FLASH_STRESS=1 python3 dev/probes/tri90.py flash16 --against e29aded4 --lengths 261 390 522 540 --check
```

## FP8 triangle row alignment

Set `TRI90_PLANE_ALIGN` to 16, 32, 64 or 128 bytes for input8,
input8-unsplit, out-in8 and fusion8. The default 16 keeps the
original square allocation. The runner reports the contraction
dimension as np and the physical row length in bytes as pitch.
The maps retain the logical bounds of the square. Use the same
pitch for both modules when checking a kernel change. Varying
the pitch between runs also changes the synthetic data seen by
each row. Use a whole-model comparison to check that changing
the layout preserves results on identical inputs.

```sh
TRI90_PLANE_ALIGN=32 python3 dev/probes/tri90.py input8-unsplit --lengths 261
TRI90_PLANE_ALIGN=64 python3 dev/probes/tri90.py out-in8 --against 731f257c --lengths 522 783 1037 --check
```

### Chai-1 attention on 114 SMs

Use `flash64` for the FP16 inputs and BF16 output or
`flash64-gated` for FP8 inputs and gated FP8 output. The driver
groups lengths by the query schedule and last key tile width,
compiling just the required specializations. FP8 requires at
least five query tiles and excludes seven. Each timing covers
one square grid. A whole call may split the grid into chunks.
Use `FLASH_VARY=1` to vary Q, K, V and gate data in both 64-channel probes.

```sh
python3 dev/probes/tri90.py flash64 --against 7d6a9ee2 --lengths 261 522 600 783 --check
FLASH_STRESS=1 python3 dev/probes/tri90.py flash64-gated --against 7d6a9ee2 --lengths 261 522 600 783 --check
```

With FLASH_STRESS=1 the bias rises at every 64-key boundary
to exercise rescaling of the running numerator and denominator.
The tensor floor charges the padded query rows and final key
tile, 64 channels of scores and 72 channels of value and sum.
The L2 estimate assumes each query group rereads K, V and bias.
The HBM estimate charges each useful input and output once.

### H100 PCIe direct edge probes

Add `--h100a` to reproduce the 114-SM choices for the FP8
direct edge kernels. Both worktrees get the same specialization
and pitch. Use revisions with the FORWARD and earlyX template
parameters (7d6a9ee2 or later). Unset TRI90_PLANE_ALIGN first.

```sh
python3 dev/probes/tri90.py out-in8 --h100a --against HEAD --lengths 261 522 783 1037 --check
python3 dev/probes/tri90.py fusion8 --h100a --against HEAD --lengths 261 522 783 1037 --check
```

The runner groups lengths by specialization to reuse each cubin.
It enables register forwarding for out-in8 from 320 tokens and
the partial early product load for fusion8 through 576 tokens.
When logical padding is needed, the plane stride rounds up to
32 bytes below 512 padded tokens and 64 bytes above. Lengths
still need to fit the direct edge geometry. Without the flag
the original fixed specializations and pitch controls remain.

### Streamed grid attention above 832 tokens

Use `flash-stream` for the FP8 query and key path with a separate
gate and `flash-stream-gated` for fused FP8 output. The latter is
restricted to 17–32 live keys in the last tile. Both time a square
grid with 32-wide heads. The separate gate uses four heads and
the fused gate uses twelve as in OpenDDE. The runner reads the query tile count
from each module to set the correct number of work items for both
one-query and two-query kernels. Compare revisions with the same
parameter structure.

In the 114-SM four-head default path, 16, 19 and 22 query tiles
(961–1,024, 1,153–1,216 and 1,345–1,400 tokens) use two queries
and a fixed five-stage ring. The 19-tile case pads the final pair.
The E4M3 path retains hardware exponential instructions. Its
schedule can be compared byte for byte with `b9c71202`.
The runner reads the stage count, tile count and final score width
from each revision separately. Older revisions can use one query or
a six-stage ring for the same length. The 17-, 18- and 21-tile
schedules still use six slots with four cycling prefix slots.

Test row chunks as well as a complete grid. A 401-row cap matches the
1,305-token default split.

```sh
FLASH_VARY=1 FLASH_QBIAS=1 TRI90_SOAK_MS=150 flock /tmp/cf-lock python3 dev/probes/tri90.py flash-stream --against b9c71202 --lengths 960 961 1000 1024 1025 1152 1153 1200 1216 1217 1305 1344 1345 1392 1393 1400 --short-batches --check
FLASH_VARY=1 FLASH_STRESS=1 flock /tmp/cf-lock python3 dev/probes/tri90.py flash-stream --against b9c71202 --lengths 1025 1088 1089 1152 1153 1200 1216 1217 1280 1281 1305 1344 1345 1392 1393 1400 --slice-rows 401 --both-sliced --short-batches --check
FLASH_STRESS=1 flock /tmp/cf-lock python3 dev/probes/tri90.py flash-stream-gated --against b9c71202 --lengths 980 1044 1305 --check
```

The printed floors apply to the candidate. The tensor estimate
includes padded rows, queries and the executed final score tile.
The L2 estimate charges a bias read per row group and K/V reads
per query group. The HBM estimate counts unique inputs and outputs.

For FP16 fusion, also run the checks below. A small
triangle projection preserves more of the residual's dynamic
range. The BF16 test buffers span 32 exponents, so rounding in
the normalization sum can expose reordered additions. The
ordinary test uses a single exponent and can miss that change.

```sh
TRI90_EXP_SPREAD=1 python3 dev/probes/tri90.py fusion --against e115fb0d --lengths 261 522 783 --check
TRI90_EXP_SPREAD=1 python3 dev/probes/tri90.py fusion-full --against e115fb0d --lengths 288 512 768 1044 --check
```

## AF3 diffusion token attention

For the learned gate at 16 heads, 48 channels and five samples,
use `flash-token` for half output or `flash-token8` for E4M3
output at scale 2. Both read half inputs. The driver uses a
nonzero query bias and shares one pair bias across samples.
Set `FLASH_VARY=1` to vary the query bias and the packed inputs.
This exposes indexing errors when changing the block grid. The
runner selects the flat or 3D grid separately for each revision.
Set `FLASH_STRESS=1` to increase bias each key tile and exercise
softmax rescaling. The dispatch follows the 114-SM H100 schedule.
It groups lengths by query tiles per block, shared memory stages,
blocks per SM, pipelining and final key tile width. Each distinct
variant compiles once and can be reused across runs.

```sh
python3 dev/probes/tri90.py flash-token --against f83dc534 --lengths 208 209 219 224 225 240 241 261 522 657 678 --check
FLASH_VARY=1 FLASH_STRESS=1 TOKEN_ROTATE=1 python3 dev/probes/tri90.py flash-token8 --against 1167a854 --lengths 261 390 522 783 1044 1305 --check
```

For the 114-SM AF3 short chain, set `TOKEN_EARLY=1` to compile
the same grid dependency instructions as the captured kernel.
Use 244–268 tokens for FP8 output and 253–268 for half output.
The hybrid AF3 projection also overlaps token attention at 513–528
in default mode. At those lengths the probe selects the wait
independently for each revision. For example, run

```bash
TOKEN_EARLY=1 TOKEN_ROTATE=1 FLASH_VARY=1 python3 dev/probes/tri90.py flash-token8 --against 060443d6 --lengths 513 522 528 --check
```

The single-kernel timer has no adjacent producer. Measure the
overlap in a warm forward call. Both revisions must support
`Early` and provide `af3/src/diffpdl.cuh`.

```sh
TOKEN_EARLY=1 TOKEN_ROTATE=1 FLASH_VARY=1 python3 dev/probes/tri90.py flash-token8 --against 709fa889 --lengths 244 256 257 261 268 --check
TOKEN_EARLY=1 TOKEN_ROTATE=1 FLASH_VARY=1 FLASH_STRESS=1 python3 dev/probes/tri90.py flash-token --against 709fa889 --lengths 253 256 257 261 268 --check
```

At 257–272 tokens the AF3 E4M3 output probe uses 16 heads × 5 samples
× 3 query pairs when the revision supports that grid. The final pair
has just one live query tile. Compare to the previous schedule with

```sh
TOKEN_ROTATE=1 FLASH_VARY=1 FLASH_STRESS=1 python3 dev/probes/tri90.py flash-token8 --against 115d4ef6 --lengths 256 257 261 272 273 522 --check --check-repeats 128
```

At 385 tokens and above, the paired layout uses a grid of five
samples × ceil(tokens / 128) query pairs × 16 heads. Each pair
fetches K/V once. The displayed block count and L2 floor refer
to the candidate. At 522 this changes both quantities relative
to the older grid of individual query tiles.

```sh
TOKEN_ROTATE=1 FLASH_VARY=1 python3 dev/probes/tri90.py flash-token8 --against b8a9be97 --lengths 384 385 522 783 1305 --check
```

The tensor estimate counts QK and PV on live tokens. HBM counts
each input once, including one pair bias and five outputs. L2
counts K/V per query group and the pair bias per sample. The
runner normally reuses one set of buffers. Set `TOKEN_ROTATE=1` to
cycle through eight distinct sets of input and output addresses.
This reduces cache reuse between launches. The byte comparison
checks the first set. Use the complete fold to measure stage times.

For Chai-1's compact layout with an implicit gate, use
`flash-token-qkv` (half output) or `flash-token-qkv8` (E4M3 output).

```sh
TOKEN_ROTATE=1 python3 dev/probes/tri90.py flash-token --against 91014c1a --lengths 522 783 1044 1305 1400 --check
TOKEN_ROTATE=1 FLASH_STRESS=1 python3 dev/probes/tri90.py flash-token-qkv8 --against 91014c1a --lengths 522 1305 --check
```

## AF3 triangle attention with 16-bit inputs

Use `flash16` for four 32-wide heads with the gate in the output
projection. The probe selects the 114-SM H100 schedule. Even query
tile counts up to 512 tokens share keys and values between two query
tiles. Other lengths through 640 keep one query tile's bias resident.

### Comparing half precision across the softmax change

After `9b16f6cd` the paired half stream uses a scaled quadratic for
six of the sixteen packed exponentials in a full key tile. On the
114-SM four-head schedule this affects 12, 14, 16, 18, 19, 20 and 22
tiles. The 19-tile extension covers 1,153–1,216 tokens.
For a comparison against hardware exponentials, leave off `--check`
on these lengths. Use 1,305 tokens as a 21-tile control. When
reproducing historical byte comparisons below, point `--root` at a
checkout of `9b16f6cd` for the candidate. Keep `--check` for changes
that preserve the arithmetic.

```bash
nvcc -arch=sm_90a -std=c++17 --use_fast_math dev/probes/exp2_pair.cu -o /tmp/exp2_pair
flock /tmp/cf-lock /tmp/exp2_pair
FLASH_VARY=1 FLASH_QBIAS=1 TRI90_SOAK_MS=150 flock /tmp/cf-lock python3 dev/probes/tri90.py flash16 --against 9b16f6cd --short-batches --lengths 750 880 1000 1100 1200 1240 1305 1400
```

The numerical probe covers 50,178 half encodings through +8, including
both zeros and masked negative infinity. It checks both packed lanes
and bounds error against the hardware instruction and a double
reference rounded to half. Verify model accuracy separately at a
length that actually dispatches the paired stream.

### Streamed bias and resident K/V

Longer inputs stream the bias. For revisions with `streamRows16`, the
long path uses four stages and rounds the last key count up to a
multiple of 16. The displayed floors use the candidate geometry.

```sh
python3 dev/probes/tri90.py flash16 --against fb5b3fe6 --lengths 261 512 522 640 657 783 1044 1305 1400 --check
FLASH_STRESS=1 python3 dev/probes/tri90.py flash16 --against fb5b3fe6 --lengths 641 656 657 672 673 688 689 704 --check
```

The resident K/V experiment in [the GH200 handoff](h100a-gh200.md)
uses four query tiles per group and one block per row and head. The runner checks each revision for the old `keepKV` launch at
705–768 in `flash16` and 961–1024 in `flash-stream`. The
current five-stage stream rounds the last product to 16 keys, including
the 48-key case at 1,000 tokens. The runner selects the reference
and candidate schedules independently. The probe bypasses the host
SM-count check. The paired full builds in the handoff test dispatch.

For `flash16` and `flash-stream`, set `FLASH_VARY=1` to vary the Q/K/V
values across rows, heads and tiles. These synthetic bits are finite as
both half and pairs of E4M3 bytes. Combine with `FLASH_STRESS=1` to
exercise changing softmax maxima and add `--check` to compare output bytes.

Grid attention uses 256-byte L2 promotion in both arms to match
`tc5a::map3`. At 385–400 and 513–528 tokens the `flash16` probe
fills the unused K8 descriptor with the four-dimensional half map
for the joint K/V load. A reference using separate loads ignores it.
Keep that map in sync with `flash90.cuh` when testing other layouts.

On the 114-SM H100 the four-head paths below stream each K/V tile
to two adjacent query tiles. The runner reads each revision separately
so older resident-bias and resident-K/V launches remain comparable.

| Probe | Paired stream | Other cases near this boundary |
|---|---|---|
| `flash16` | 705–768 and 833–896 | 769–784 keeps resident bias, 785–832 streams one query at a time |
| `flash8-full` | 721–768 with at least 96 rows | 769–832 keeps resident bias |
| `flash-stream` | 833–896 | 897 starts the next grid |

Use `--grid-rows` to exercise a partially filled final group on the
8-bit twelve-tile path. Check ordinary and high-contrast inputs.

```bash
export FLASH_VARY=1 FLASH_QBIAS=1
for stress in 0 1; do
  export FLASH_STRESS=$stress
  python3 dev/probes/tri90.py flash16 --against a5df9666 --lengths 705 768 769 784 785 800 832 833 896 897 --check
  python3 dev/probes/tri90.py flash8-full --against a5df9666 --lengths 721 747 768 --grid-rows 97 --check
  python3 dev/probes/tri90.py flash-stream --against a5df9666 --lengths 833 848 864 896 897 --check
done
```

## Board energy for flash probes

Set `TRI90_ENERGY_MS=700` on an idle GPU with NVML energy counters.
Each arm runs six additional batches in alternating order after
the normal timing pass. Batch sizes use the median kernel time
to target the requested duration (250–10,000 ms). The printed
mJ per launch is the median of the six counter differences
divided by their launch counts. This includes all board energy
during those batches. It excludes compilation, initial timing
and the byte comparison. Increase the duration if short samples
vary with NVML update timing. Recheck full calls under the power
cap since kernels outside attention can run at different clocks.

```sh
TRI90_SOAK_MS=500 TRI90_ENERGY_MS=700 FLASH_VARY=1 FLASH_STRESS=1 \
  python3 dev/probes/tri90.py flash8-full --against 4fcf5ac2 --lengths 600 615 --check
```

## Time a diffusion chain

On the 114-SM H100 PCIe, run this from the repository root.

```bash
flock /tmp/cf-lock bash dev/probes/diff_chain.sh 7 6 5 3 7
```

The script compiles the production five-sample normalization, SwiGLU
and down projection at 261 tokens together. It rotates 24 synthetic
weight sets and feeds each projection into the next residual update.
It omits token attention and replays one CUDA graph per 24 blocks. The timing
includes any gaps from host submission. Each process discards four
warmups and reports the median and range of nine batches of 960 chains.

To compare SwiGLU layouts in ABBA order, run the following commands.
Both layouts pack the same raw weights before timing. The probe fixes
the down projection to the 261-token variant even when varying length,
so use this to isolate a layout change within the chain. Check the full
forward separately for production dispatch and padding.

```bash
CHAIN_COMPARE=1 CHAIN_N=261 flock /tmp/cf-lock bash dev/probes/diff_chain.sh 7
CHAIN_COMPARE=1 CHAIN_N=522 flock /tmp/cf-lock bash dev/probes/diff_chain.sh 0
```

Each argument selects the consumers that can launch early. Add 1 for
normalization, 2 for SwiGLU and 4 for projection. The runner brackets
the list with ordinary launches (0) in each precision. It checks all
13 final residual arrays per process against the first run in the same
precision, including the warmups. The full model also accepts bit 8 for token
attention. Its default `AF3_DIFF_PDL=15` enables all four consumers
in eligible graphs. Set `AF3_DIFF_PDL=0` to retain the custom QKV
projection with ordinary launches, or `AF3_DIFF_QKV=0` to restore the
library QKV projection in the 261-token window. Compare against a
pre-change binary to include the cost of the new device instructions.
The synthetic chain alone cannot establish a forward speedup.

For the output and down projections, use the five-kernel
probe below. It runs two normalizations, the attention output projection,
SwiGLU and the down projection, with five samples padded together to a
multiple of 16 rows. The first normalization feeds the output projection
directly. QKV and attention are omitted. Each batch contains 384 chains.

```bash
CHAIN_WAVE=8 CHAIN_N=261 flock /tmp/cf-lock bash dev/probes/diff_chain.sh 15
CHAIN_WAVE=1 CHAIN_N=261 flock /tmp/cf-lock bash dev/probes/diff_chain.sh 15
CHAIN_WAVE=1 CHAIN_N=390 flock /tmp/cf-lock bash dev/probes/diff_chain.sh 0 7
CHAIN_WAVE=1 CHAIN_N=522 flock /tmp/cf-lock bash dev/probes/diff_chain.sh 0 7
```

With `CHAIN_WAVE=8` (FP8), use 244–268 tokens. Mode 0 uses the
dynamic-K 192-row projections. The fixed-K projections use 152 rows,
one activation transfer per panel and one output transfer per tile.
Both arms use the same FP8 SwiGLU and launch overlap.

With `CHAIN_WAVE=1` (half), at 253–268 tokens mode 0 uses the dynamic-K kernel
with 152-row tiles. All modes keep the same launch overlap. At
375–393 and 519–537 tokens, mode 0 uses cuBLAS and ordinary
launches. The fixed-K kernels use 104 and 144 rows respectively.
Mode 1 switches the attention output to fixed K, mode 2 switches
the down projection and mode 3 switches both. The script runs
0, 3, 1, 2, 3, 0 for each requested mask, comparing the residuals
to the first mode 0 run.

For 519–537 tokens, use `CHAIN_DIRECT=1` with the same mode bits
to compare the 192×96 direct stores with the original projections.
The control uses 144-row tiles for half. For FP8 it uses 152-row
tiles for the attention output and the production cuBLASLt plan
for the down projection. Both arms use the persistent SwiGLU kernel.
Only the half chain uses programmatic dependent launches. Weight
packing happens before capture. The script compares the accumulated
residual bytes after every batch, including warmup.

```bash
CHAIN_DIRECT=1 CHAIN_WAVE=8 CHAIN_N=522 flock /tmp/cf-lock bash dev/probes/diff_chain.sh 15
CHAIN_DIRECT=1 CHAIN_WAVE=1 CHAIN_N=522 flock /tmp/cf-lock bash dev/probes/diff_chain.sh 15
```

### Long direct stores

At 1,268–1,305 tokens CHAIN_DIRECT compares with cuBLAS on the
two half projections or cuBLASLt on the FP8 output projection.
FP8 down always uses cuBLASLt. Both arms use the persistent up
projection, five samples, no PDL. The probe forces the long direct
kernel even where the host retains the faster library plan.
Test both sides of each 32-row boundary. At 1,302 tokens there
are 6,512 padded rows and at 1,305 there are 6,528.

```bash
for n in 1302 1305; do
  for w in 1 8; do
    CHAIN_DIRECT=1 CHAIN_WAVE=$w CHAIN_N=$n flock /tmp/cf-lock bash dev/probes/diff_chain.sh 15
  done
done
```

### Check the short and persistent SwiGLU projections

```bash
flock /tmp/cf-lock bash dev/probes/diff_chain.sh check-up
```

This checks all 36 padded half row counts and all 114 five-sample
FP8 lengths in the 14-, 21- and 34-tile windows on 114 SMs. It
also checks the 25 five-sample FP8 lengths at 244–268 tokens.
The short FP8 kernel packs the first 64 and last 32 channels
separately for direct global stores. Each candidate uses the
same raw weights as its reference, and the check covers 16
guard rows beyond the output.
The projection uses independent random inputs and weights. For
graph dependencies also compare a warm forward in each precision.
See the [PTX and CUDA checks](../astra/HOPPER.md#read-the-ptx-isa-alongside-the-cuda-programming-guide).

The half kernel now uses FP16 accumulation and packed SiLU. The
persistent probe checks the result for all 24 sets of raw weights
against a separate warp-level mma.sync implementation at 522, 783
and 1305 tokens. It also checks repeated graph launches and compares
the last graph result with the independently computed last block.
The generic 32-channel layout uses FP32 accumulation and times a
different schedule. Compare repetitions within each arithmetic mode.
For speedups against the previous persistent kernel, use the parent
revision's binary.

```bash
TMPDIR=/dev/shm flock /tmp/cf-lock bash dev/probes/diff_chain.sh persistent
```

### Compare a scratch diffusion kernel to the checkout

Set `CHAIN_VARIANT` to an absolute directory containing a modified
`upswiglu90.cuh`, `denoisegemm90.cuh` or `norm.cuh`. For normalization
use the fragment generated at the start of `diff_chain.sh`, including
the sigmoid helpers and epsilon. The script compiles two small probes
in parallel. A uses the checkout, B searches the scratch directory first.
Neither build touches the model executable. For example, after editing
a copy of `af3/src/upswiglu90.cuh` in `/tmp/trial`, run

```bash
export CHAIN_VARIANT=/tmp/trial
CHAIN_UP_ONLY=1 flock /tmp/cf-lock bash dev/probes/diff_chain.sh
flock /tmp/cf-lock bash dev/probes/diff_chain.sh
CHAIN_WAVE=1 CHAIN_N=522 flock /tmp/cf-lock bash dev/probes/diff_chain.sh
unset CHAIN_VARIANT
```

Each command runs ABBA and stops at the first differing byte.
The first two use the transposed layout at 261 in both precisions.
Use `CHAIN_CT=0` for the original layout. The third uses half mode 3
and selects the layout by length. Variant comparisons default to mask
15 and take precedence over `CHAIN_COMPARE`. They compare the same
layout and mask across builds. Check that the selected path actually
calls the changed kernel.

`CHAIN_UP_ONLY=1` runs only the SwiGLU projection with fixed synthetic
input, 24 rotating weight sets and dependent launch disabled. It saves
the final output of each timed batch and runs each weight set separately
outside timing for a full byte comparison. The chain instead compares
the residual after each batch, including warmups. Run both before
promoting an isolated win to a full forward test.

### Sweep the paired-lane grid output

Run this in Bash to check every length in the three grids against the shared
output implementation. The driver forces one specialization at a time.
The 8-bit path uses separate probe names for tails of 1–16 and 17–64
keys. Both modes write half output and compare the entire result.

```bash
export FLASH_VARY=1
for start in 257 385 513; do
  opt=()
  if (( start < 513 )); then opt=(--short-grid); fi
  flock /tmp/cf-lock python3 dev/probes/tri90.py flash16 --against 09e9f39b \
    --check --lengths $(seq "$start" "$((start+63))")
  flock /tmp/cf-lock python3 dev/probes/tri90.py flash8 --against 09e9f39b \
    "${opt[@]}" --check --lengths $(seq "$start" "$((start+15))")
  flock /tmp/cf-lock python3 dev/probes/tri90.py flash8-full --against 09e9f39b \
    "${opt[@]}" --check --lengths $(seq "$((start+16))" "$((start+63))")
done
```

Set `FLASH_STRESS=1` for repeated rescaling. For warm timings,
unset it and set `TRI90_SOAK_MS=500`.

### Check triangle projections without copying full outputs to the host

`toutgin90.sh` counts differing bytes on the GPU before timing.
The input probe still ignores only signed zero differences in the
specified FP8 padding. In `--row-fold` mode, the GPU also computes
double-precision partial sums for relative L2 over the live channels.
The host reduces the partials in a fixed order. The order differs
from a sequential CPU sum, so very small rounding differences are
possible. The timing interval excludes both checks.

For example, these checks compare the input kernel with the current
commit and measure the folded projection with cold caches.

```bash
TIN_REF=HEAD flock /tmp/cf-lock bash dev/probes/toutgin90.sh --input 261 522 1000
PROBE_COLD=1 flock /tmp/cf-lock bash dev/probes/toutgin90.sh --row-fold 600 1000 1400
```

On an H100 PCIe, an experimental folded projection at 1,400 tokens
took 15.14 s with host checks and 0.69 s with device checks for the
whole 8-bit probe process after compilation. The corresponding 16-bit
times were 10.20 s and 0.74 s. Byte counts and reported relative errors
agreed at 600, 1,000 and 1,400 in both modes. These timings describe
probe turnaround only.

### Time the column transition and the next triangle input together

Use this when an output layout or cache hint might change the cost
of the next read. The driver compiles the reference column producer
from `GOUT_REF` (default HEAD) and the candidate from `GOUT_SRC`
(default `af3/src`). Both call the same outgoing triangle input on
the updated BF16 pair. Use a scratch include directory with just
`gout90.cuh` for a single-header experiment. Use the same triangle
and transition helpers for both arms.

```bash
flock /tmp/cf-lock bash dev/probes/toutgin90.sh --chain 261 522 783
GOUT_SRC=/tmp/candidate GOUT_REF=HEAD flock /tmp/cf-lock bash dev/probes/toutgin90.sh --chain 261 522
GG_REF=HEAD flock /tmp/cf-lock bash dev/probes/toutgin90.sh --bridge 261 522
```

The chain requires lengths for which both arms actually fuse the
column transition. It compares all bytes of the updated pair and
both padded triangle planes. The bridge tests the earlier row
output and column input, including QKV and bias. For each check
the outputs are distinct. For timing, both arms reuse the same
addresses and restore the initial pair before each timed batch.
These synthetic timings cover repeated launches and can overstate
reuse compared with a full forward that interleaves other kernels.

For cache-policy experiments also run with `PROBE_COLD=1`. This
resets persisting lines to normal priority, reads 128 MiB of
scratch space from the SMs after each pair reset and
times one launch sequence per batch instead of eight. This adds
cache pressure without guaranteeing that every line was evicted.
A hit on data left by the preceding arm can reverse the apparent
result. Test both arms against the same source as a control and
verify the result on interleaved full forwards in separate
processes.

### Four-row half attention on 114 SMs

For streamed half attention at 641–704 and 833–1,400 tokens, the
driver prepares a 32 × 64 × 4 unswizzled Q box in mq8 and a
32 × 64 × 2 × 4 K/V box with a 64-byte swizzle in mk8. These
are FP16 maps. Older streamed half kernels ignore both fields.
Each sliced launch gets its own base and extent. To include
partial row groups and all four widths of the last product, run

```bash
export FLASH_VARY=1 FLASH_QBIAS=1 TRI90_SOAK_MS=300
flock /tmp/cf-lock python3 dev/probes/tri90.py flash16 --against f19f3c96 --check --short-batches --lengths 641 656 657 672 673 688 689 704 833 848 865 896 929 961 1024 1044 1100 1170 1245 1305 1377 1400
flock /tmp/cf-lock python3 dev/probes/tri90.py flash16 --against f19f3c96 --check --short-batches --lengths 1044 1305 1400 --slice-rows 401 --both-sliced
```

Use total_ratio across 40 batches of two calls. FLASH_STRESS=1
with --check-repeats 3 exercises repeated maximum changes.

### Token K/V channel planes

The single-item probe reads the mapping from each revision. The
older layout loads both channel widths of K then both of V.
The newer one uses a 4D box for each width and 128-byte L2
promotion on private operands. Both arms share input data, with
the bias repacked when the two revisions have different pitches.

```bash
for kernel in flash-token flash-token8 flash-token-qkv flash-token-qkv8; do
  TOKEN_ROTATE=1 FLASH_VARY=1 FLASH_QBIAS=1 TRI90_SOAK_MS=100 python3 dev/probes/tri90.py "$kernel" --against a3bf60e2 --lengths 193 200 225 256 261 272 319 384 385 400 522 548 600 640 783 800 1000 1044 1200 1305 1400 --check --check-repeats 3
done
```

Repeat with FLASH_STRESS=1. Use TOKEN_EARLY=1 at 200, 261, 320
and 384 on the first two targets, and also 522 on flash-token8.

### Detect overflow in token attention

```bash
for test in 1 2; do
  TOKEN_PLATEAU=$test python3 dev/probes/tri90.py flash-token --lengths 600 1000 1400 || exit 1
done
```

This runs one synthetic correctness check per kernel, with timing disabled.
Use `--against` to check two kernels independently. Leave `--check` off.
Q, K and gate are zero. The first 64 keys have zero log2 bias and
the last 64 have +24. Test 1 uses +5 in the middle and V=35 throughout.
Test 2 uses +4 and V=55. With constant V, normalized attention returns V
and the sigmoid gate halves it. The probe checks every half output
against V/2 within 0.25 and reports nonfinite values separately.
The tolerance allows rounding over many tiles. This test catches
overflow that propagates to the output. It cannot certify intermediate
range or substitute for accuracy checks.

Use `TOKEN_PLATEAU=3` for selective retry. This uses the bias from test 2
with V=55 only for head zero of sample zero and V=35 elsewhere.
The checker evaluates each output against its own expected value.
At 1,400 tokens an unguarded +4/0 half PV failed on 67,200 of
5,376,000 outputs. Include lengths 1343, 1344 and 1345 to straddle
the first failing full tile and exercise a single live query group.

### Four-row tail at 19 query tiles

On a 114-SM H100 the AF3 stream kernels use six groups of 19 blocks
for 1,153–1,216 tokens. Within a group, 18 blocks each process two
queries on two rows. The last processes one query on four rows.
The probe reads this layout from the compiled kernel so each arm's
traffic and tensor floors account for its own padding. Even a one-row
slice needs all six groups to preserve block numbering.

Run from the checkout with the parent revision as the comparison arm.

```bash
for mode in flash16 flash-stream; do
  FLASH_VARY=1 FLASH_QBIAS=1 python3 dev/probes/tri90.py "$mode" \
    --against HEAD^ --lengths 1153 1185 1200 1216 --slice-rows 399 \
    --both-sliced --short-batches --check --check-repeats 3
done
```

With 1,200 tokens use 400 rows to test an even partition and 399 to
exercise a short last slice. At 1,201 tokens a 400-row slice leaves
exactly one row.

For 1,281–1,312 tokens in half mode, 108 blocks process pairs and six
process the last query. This gives the four-row tail its own queue.
Probe both sides of the last-key cutoff and the one-row remainder.

```bash
FLASH_VARY=1 FLASH_QBIAS=1 python3 dev/probes/tri90.py flash16 \
    --against HEAD^ --lengths 1281 1297 1305 1306 1312 1313 \
    --slice-rows 435 --both-sliced --short-batches --check --check-repeats 3
```

### Long attention grids

For `flash16` and `flash-stream`, select one row chunk with
`--grid-rows`. Use lengths from 1,401 through 4,224 in
a separate invocation. The key length stays at the requested token
count. Set 257 rows and `FLASH_STRESS=1` to exercise a short final
group and repeated softmax rescaling.

```bash
for mode in flash16 flash-stream; do
  FLASH_VARY=1 FLASH_QBIAS=1 python3 dev/probes/tri90.py "$mode" \
      --against HEAD^ --lengths 1401 2047 2048 2050 2113 4096 4097 4224 \
      --grid-rows 256 --short-batches --check --check-repeats 3
done
```

## Four-query pair attention

Use a single full grid per invocation. For example, with the scaled
four-row kernel in the working tree, compare to the preceding dispatch.

```bash
export FLASH_VARY=1 FLASH_QBIAS=1
python3 dev/probes/tri90.py flash16 --quad --against 803cdbee --lengths 600 --relative
python3 dev/probes/tri90.py flash-stream --quad --against 803cdbee --lengths 1000 --relative
```

At 577–1400 tokens, `--quad` selects the extracted kernel even if
the model's runtime guards would choose another path. For 8-bit at
577–832 use `flash8` for a final tile of 1–16 keys and `flash8-full`
otherwise. Each arm gets its own TMA maps and work count. In the
parent this includes three-row FP8 and two-query FP16 kernels.
The printed floor describes the candidate.

Use `--check` for an exact comparison. For changed arithmetic,
`--relative` reports the L2 norm of the difference divided by the
reference norm and the maximum absolute difference in FP16 outputs.
It rejects nonfinite differences and a zero reference norm. It sets
no acceptance threshold. Recheck with full folds and the seed-spread
test. Synthetic logits can change how often the softmax rescales.

### Diffusion attention with approximate exponentials

For a numerical change, use `--relative` with `flash-token` or
`flash-token8`. The latter compares decoded E4M3 values in storage
units. The relative L2 ratio is invariant to the common output
scale. The maximum difference is in scaled units. The check rejects
nonfinite differences and zero reference norm. It checks the first
buffer of the rotating set before timing. Use the full seed-spread
test separately.

```sh
export FLASH_VARY=1 TOKEN_ROTATE=1
for kernel in flash-token flash-token8; do
  TOKEN_EARLY=1 python3 dev/probes/tri90.py "$kernel" --against 67e7d111 --lengths 261 --relative
  python3 dev/probes/tri90.py "$kernel" --against 67e7d111 --lengths 600 1000 1400 --relative
done
```

H100 PCIe, five samples. Replaced the packed exponential of
score minus running peak with NEON 89061c9f's linear approximation
in a scratch tok90K. Each group of four packed scores used either
two, three or four approximations. Speedup over 67e7d111 follows.

| Output | Tokens | Two | Three | Four |
|---|---:|---:|---:|---:|
| Half | 261 | 1.002x | 1.006x | 1.009x |
| Half | 600 | 1.029x | 1.030x | 1.033x |
| Half | 1000 | 1.042x | 1.044x | 1.048x |
| Half | 1400 | 1.037x | 1.045x | 1.048x |
| E4M3 | 261 | 1.027x | 1.031x | 1.034x |
| E4M3 | 600 | 1.031x | 1.033x | 1.031x |
| E4M3 | 1000 | 1.044x | 1.044x | 1.053x |
| E4M3 | 1400 | 1.035x | 1.047x | 1.048x |

At 1000 tokens the half kernel took 72.11 → 68.80 µs with all
four approximations, 1.91× the 36.0 µs HBM floor. At 261 it
took 15.90 → 15.76 µs, 2.52× the 6.2 µs floor. The small
261 improvement leaves memory traffic and scheduling as better
next targets. Keep the token change out of the triangle experiment
to isolate the numerical effect.

### Token mass near a rounding boundary

Run WARP's 200-key stress case on the 114-SM H100. These checks cover
the final gated half output, including the reduction and PV product.

```bash
TOKEN_PLATEAU=4 python3 dev/probes/tri90.py flash-token --lengths 200
TOKEN_NATIVE=1 TOKEN_PLATEAU=4 python3 dev/probes/tri90.py flash-token --lengths 200
```

Q, K and gate logits are zero. The first tile sets the running peak
to 1/512 with 63 other scores at −64. The next 57 scores are 7.6171875
and the final 79 are 7.19921875 in log2 units. Only the 57 higher
scores have V equal to one. The gate halves the resulting probability
mass. On CUDA 12.8 the packed 0x04f4 path gave 0x3413 and native gave
0x33dd for every element, a difference of 1.78223 percentage points
after doubling the rounded half outputs. This test pins an observed
case and does not establish a general error bound.

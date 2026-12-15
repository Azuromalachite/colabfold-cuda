# What to try on a 114-SM H100 PCIe

This is a review of [NVIDIA's Hopper Tuning Guide, sections 1.2–1.4](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)
against AF3 on this machine. Ratios in this note are kernel or memory
measurements. Use [the end-to-end results](../af3.md) to judge a fold.

## Choose a grid before a tile

The PCIe card reports 114 SMs and a 350 W power limit. Our local
[throughput probe](../probes/sol.cu) measured 371.6 trillion FP16
multiply-accumulates/s and 1.949/1.986 TB/s read/write. Use those
rates for bounds here. A kernel designed for 132 SMs can lose a
whole wave even when its instruction sequence is excellent.

For QKVG at 522 tokens, five samples give 2,610 rows, padded to
2,624. There are 3,072 output channels. At one block per SM the
following are the counts for a regular tiled launch, or equivalently
the distribution of work across persistent workers.

| Tile | Tiles | Waves on 132 SMs | Waves on 114 SMs | Last wave on 114 SMs |
|---|---:|---:|---:|---:|
| 128 × 256 | 252 | 2 | 3 | 24 |
| 192 × 192 | 224 | 2 | 2 | 110 |
| 192 × 128 | 336 | 3 | 3 | 108 |

With 192 × 192 the next two measured grids have 336 and 544 tiles
at 783 and 1,305 tokens. The gaps to peak are still substantial.
For 3,920 padded rows, the useful math needs 24.89 µs, while a
single read of inputs and weights and write of output needs 17.64 µs.
The actual persistent kernel takes about 49 µs. Those two floors
overlap. Adding them would overstate the minimum.

## Account for the whole SM

[Occupancy and the unified cache](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)
constrain which changes can help. The runtime reports 233,472 bytes
shared per SM and 232,448 available to a block. For the persistent
projection, three slots of two 192 × 64 half panels cost 147,456
bytes. Three independent 64 × 192 output panels cost another 73,728.
With 128 bytes for barriers and alignment this is **221,312 bytes**.
That requires the 228 KiB carveout. A fourth input stage with the
same output buffering cannot fit. Reaching the 196 KiB carveout
would require shrinking the data footprint by more than 20 KiB,
even before the per-block reservation.

The 512-thread kernel has 16 resident warps out of 64. One group
of four donates registers, leaving 32 per producer thread and 160
per consumer thread. The total is 65,536, exactly the SM register
budget. The compiler reports a static 128 registers/thread and
zero spills. A 416-thread version with one producer warp spilled
in the 192-column epilogue. Its smaller thread count did not permit
a second resident block. Check both occupancy and spill traffic
before spending effort on the number of threads.

## TMA and clusters

The [projection](../../af3/src/denoisegemm90.cuh) uses one issuer to
bring in X and W while three groups accumulate. Every warp releases
a slot only once its matrix instructions have finished reading it.
Each group stores through its own swizzled shared buffer. It waits
for the previous store to finish reading the buffer just before
overwriting it. This lets that store overlap the next matrix product.
Consecutive workers share X, reducing the active row footprint.

CUDA's cluster occupancy query on that exact kernel gives

| Blocks per cluster | Active clusters | Active blocks |
|---:|---:|---:|
| 1 | 114 | 114 |
| 2 | 57 | 114 |
| 4 | 27 | 108 |
| 8 | 13 | 104 |

With 16 column tiles and 114 workers, consecutive even/odd ranks
advance by an even stride. They stay on the same row tile at every
iteration and finish together. Multicasting X should cut the sum of
requested X and W input bytes by 25% before caches. Four-block
clusters would push the 224-tile grid to three waves, so the trial
used pairs. The occupancy figures above are estimates for the
independent kernel under a hypothetical cluster launch.

**Two-block multicast lost in every trial.** Each producer first
waits until its local consumers release a slot. Rank 1 signals
rank 0 with a remote barrier. First we signaled after issuing W,
then before W to overlap the handshake with the transfer. Finally
both ranks signaled each other and each multicast half the X tile.
These are µs per projection with identical output bytes.

| Tokens | Independent | After W | Before W | Split X |
|---:|---:|---:|---:|---:|
| 522 | 32.30 | 42.68 | 38.79 | 43.29 |
| 783 | 48.31 | 61.90 | 56.66 | 64.20 |
| 1,305 | 77.88 | 96.73 | 90.44 | 101.48 |

Moving the signal helped, but sharing that panel also couples two
independent pipelines. Revisit this only with a way to remove the
round trip or a larger shared fraction. The instruction semantics
are in the [PTX reference](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html).

For distributed shared memory, first identify a real cross-block
consumer. The local output panels have none. If sharing fragments
across ranks, arrange contiguous, aligned 32-byte segments and
measure against direct multicast. For TMA reductions, a write
that replaces an output needs no addition. A residual update could
use reduction only if the previous value is ready, the destination
has the required precision, and the change preserves rounding
and ordering. A split-K reduction needs its own numerical checks.

## Cache and compression

The device reports 50 MiB L2 and a maximum 31.25 MiB persistence
reservation. The 24 QKVG half weight sets alone occupy 108 MiB.
Reserving a window for every layer's streaming weights cannot keep
them all hot. The earlier whole-pair experiment in [the AF3
log](../af3.md) slowed both trunk and diffusion on an A100. A
short-lived window for genuinely reused data needs an A/B test
including the following stage and reset of the cache policy.

[CUDA virtual memory management](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/virtual-memory-management.html)
allows an allocation to request inline compression. Check both
device support and the attribute actually granted by the driver.
The allocation still occupies its full virtual size. The
[read probe](../probes/hopper_memory.cu) alternates two 128 MiB
allocations with matching contents, checks per-thread sums and
times 24 streaming passes per batch. A second reader issues one
16 KiB bulk transfer per block and samples a word after each copy.
Numbers are effective TB/s, plain → compression requested and granted.

| Input | Full checksum | Bulk copy |
|---|---:|---:|
| Local AF3 bundle, first 128 MiB of raw shard 000 | 1.748 → 1.740 | 1.840 → 1.840 |
| Dense synthetic half | 1.741 → 1.742 | 1.841 → 1.838 |
| Half with 50% individual zeros | 1.743 → 1.744 | 1.838 → 1.840 |
| Half with 50% zeros in 64-element groups | 1.743 → 1.757 | 1.841 → 1.854 |
| All zero | 1.743 → 1.776 | 1.839 → 1.872 |

The file measurement covers storage bytes. The runtime converts
the weights before use. The weak all-zero control limits what can
be inferred about the compressor. There is no case here for changing
the model allocator without measuring real buffers, stores and
end-to-end time.

## Other sections of the guide

* **Host and device work.** Measure a warm server call, separate
  graph capture from replay, and keep the 24 different weight
  buffers in microbenchmarks. A single repeatedly cached matrix
  changes the question. Check coalescing of the full output and
  avoid per-lane branches in the main loop. TMA bounds handle
  the last partial row tile here.
* **FP32 and DPX.** FP32 scalar throughput matters for the gates,
  normalization and attention reductions. Faster scalar arithmetic
  does not increase WGMMA throughput. The packed half maxima in
  [token attention](../../af3/src/tok90.cuh) already compare two
  values per instruction. Inspect generated instructions before
  proposing integer dynamic programming instructions for floating
  softmax. Preserve infinity masks and NaN behavior.
* **Compatibility and NVLink.** Build the architecture-specific
  instructions for sm_90a and retain the existing fallback for
  other devices. The benchmark uses one GPU, so peer access and
  NVLink do not shorten its critical path.

## Read the PTX ISA alongside the CUDA Programming Guide

Use the [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)
for instruction ordering, then the [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)
for the launch and graph behavior surrounding the kernel. These
are the checks for `tokenProductK` in
[denoisegemm90.cuh](../../af3/src/denoisegemm90.cuh). They also
identify which waits can move without changing the result.

| Question | Instruction or API | Check in the implementation |
|---|---|---|
| Can the grid start early? | `griddepcontrol.launch_dependents` | All blocks can signal. Execution must also work if the scheduler serializes both grids. |
| Can it read the residual output? | `griddepcontrol.wait` | Preload only read-only weights before waiting. Start the X copies after waiting. |
| Is the input slot ready? | `mbarrier.try_wait.parity` | One expected arrival and 49,152 bytes for two 192 × 64 half panels. |
| Can the producer overwrite it? | `wgmma.wait_group 1` and the empty barrier | Each of 12 consumer warps releases the previous slot once, through lane 0. |
| Can the gate read the accumulators? | `wgmma.wait_group 0` | Finish the last group before the ordinary arithmetic and half conversion. |
| Can TMA see the shared stores? | `fence.proxy.async.shared::cta` and `bar.sync` | Every writer fences, then all 128 threads owning that panel meet before the issuer copies it. |
| Can the group overwrite its output panel? | `cp.async.bulk.wait_group.read 0` | The same issuer waits for the previous read, then synchronizes its group before new writes. |
| Can the kernel finish? | `cp.async.bulk.wait_group 0` | The issuer drains its writes. The next consumer still respects its grid dependency. |

### What can overlap

[Programmatic dependent launch](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html)
allows early scheduling. It leaves data visibility to an explicit
dependency check. In [diffpdl.cuh](../../af3/src/diffpdl.cuh),
`Scope` enables the launch attribute during eligible stream
capture. In both SwiGLU variants, the first three weight panels
are independent of the preceding normalization. After the wait,
the producer submits three X transfers and continues at K panel
three. The next output tile restarts at panel zero. The ordinary
launch must work with exactly the same data dependencies. Avoid a
producer that needs a concurrently running successor to make
progress.

[Asynchronous data copies](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)
use different completion mechanisms in the two directions. A
consumer waiting for input checks the transfer barrier. For an
output copy, only the submitting thread tracks the bulk group.
That is why every group has its own issuer and output panel. The
read wait can move past the next matrix product because that product
uses separate shared storage. Moving the wait past the next panel
write would risk overwriting a source still being read.

### Invariants to recheck after changing tile sizes

* **Barrier parity.** The PTX section on `mbarrier` phases requires
  a successful wait before another arrival advances the reused
  barrier. Three slots divide 12 half panels or six FP8 panels
  evenly. Each slot completes four or two phases per tile, so
  every tile starts at parity zero. A four-slot half version
  would complete three phases per tile and would have to flip
  parity. A four-slot FP8 version must also rotate the start slot.
  Changing only the stage count is unsafe.
* **Register budgets.** The PTX section on `setmaxnreg` requires
  uniform participation across each warp group. All four producer
  warps donate before the other producer lanes exit. Each consumer
  group requests 160 registers per thread once. The request can
  block, so do not make the producer wait on consumers before it
  has released registers.
* **Register fences.** The PTX section on `wgmma.fence` distinguishes
  an uninterrupted sequence of same-shape matrix accumulations
  from normal register accesses. Tested keeping only the first
  fence per tile with the existing waits and slot releases. CUDA
  12.8 ptxas inserted 11 barriers back in each variant (C7519).
  Disassembly still showed 12 `WARPGROUP.ARRIVE`, 12
  `WARPGROUP.DEPBAR.LE` and 48 `HGMMA.64x192x16.F32` instructions
  in each kernel. Keep the explicit fences. Reducing the number
  of source instructions alone did not reduce these machine
  instruction counts.

## Packing the FP8 SwiGLU output

Each lane needs four neighboring bytes to use a 32-bit register
in the matrix store. Within a group of four lanes, lane q handles
two channels from each of two successive eight-channel groups.
Place channels 4q and 4q+1 in the first group and 4q+2 and 4q+3
in the second. Repeat that ordering for the values paired with
the gates. This moves the permutation into weight packing. The
kernel can now convert two pairs, combine them locally, and store
four registers with one matrix store. A 32-byte swizzle matches
the width of each output stripe. Three 64 × 96 byte output panels
plus three input slots and barrier space use 166,016 bytes.

The cache key distinguishes this order from both the ordinary
32-channel groups and the unpermuted eight-channel groups used
by the transposed kernel. The scales and FP32 operations stay
in the same order. Only the two-part projection uses this layout.

## Reproduce

Run from the checkout root with CUDA on PATH. The optional file
argument to the memory probe must contain at least 128 MiB.

```bash
nvcc -arch=sm_90a -O2 --use_fast_math -std=c++17 -DPROBE_QKV \
  dev/probes/dgemm90.cu -lcuda -lcublas -o /tmp/qkv
PROBE_OCCUPANCY=1 flock /tmp/cf-lock /tmp/qkv 3920 3072 768
nvcc -arch=sm_90a -O2 -std=c++17 dev/probes/hopper_memory.cu -lcuda -o /tmp/hmem
flock /tmp/cf-lock /tmp/hmem
flock /tmp/cf-lock bash dev/probes/diff_chain.sh check-up
flock /tmp/cf-lock bash dev/probes/diff_chain.sh quad
```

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

## Reproduce

Run from the checkout root with CUDA on PATH. The optional file
argument to the memory probe must contain at least 128 MiB.

```bash
nvcc -arch=sm_90a -O2 --use_fast_math -std=c++17 -DPROBE_QKV \
  dev/probes/dgemm90.cu -lcuda -lcublas -o /tmp/qkv
PROBE_OCCUPANCY=1 flock /tmp/cf-lock /tmp/qkv 3920 3072 768
nvcc -arch=sm_90a -O2 -std=c++17 dev/probes/hopper_memory.cu -lcuda -o /tmp/hmem
flock /tmp/cf-lock /tmp/hmem
```

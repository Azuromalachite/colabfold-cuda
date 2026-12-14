# Radical ideas for cf-af3 on the GH200 - a working list

Written 2026-12-13 at the user's request ("document your crazy ideas then go through them one by one"). Each idea is taken
in order: a first experiment that can fail fast, at least three tuning rounds before it is dropped, and a line here saying
what happened. Rules that bound every idea: no settings change; nothing the output depends on is skipped or reused; an
approximation passes `dev/seedspread.py` against main at 261 and 500+ tokens with the saturation probe clean; both columns
(default and `--no-fp8`) are reported.

## What the measurements say to aim at

- Every large trunk kernel sits at 35-60% of the tensor rate it uses, within 1.5-2x of what its own design allows
  (dev/af3.md, dev/ef2.md: the per-kernel harnesses and phase clocks). Tuning them further buys single percents.
- The card is POWER-CAPPED through a fold (software cap active in every busy sample, 1,800 of 1,980 MHz): work that is
  only moved in time comes back as a lower clock. Three overlap/pipelining forms lost today for that reason.
- So the ideas below remove bytes, launches, passes over the pair, or joules - not idle time.
- A 128-channel pair block at 522 tokens (Boltz-2, default column, per block): triangle multiplication out + in ~0.53 ms,
  row attention ~0.55 ms, column attention + transition ~0.75 ms. The pair (35 MB in bf16) is read and written by nine
  kernels a block: tin, toutg, tin, toutg, gin, (flash), goutg, gin, (flash), goutTrans.

## The list

| # | idea | attacks | could be worth | risk | status |
|---|---|---|---|---|---|
| 1 | Fuse each pointwise OUTPUT with the next sub-layer's pointwise INPUT (toutg+tin, toutg+gin, goutg+gin, goutTrans+tin): the pair read and written 5 times a block instead of 9, one LayerNorm pass saved at each seam | bytes, launches, LayerNorm work | 5-10% of the trunk, both columns, exact | medium: four fused kernels, shared-memory budget | NEXT |
| 2 | One persistent kernel for a whole pair block's pointwise work, tiles resident in shared memory between the global steps (contraction, attention) | bytes, launches | beyond #1 only if the global steps can be interleaved per tile - they cannot for the contraction; kept as #1's limit | high | folded into #1 |
| 3 | The pair transition's products in e4m3 (ESMFold2's plan on the 128-channel kernel) | arithmetic rate | 1.1-2.7% of a fold, default column | accuracy | KEPT 2026-12-13: goutTrans90K E8, 278 -> 221 us a call; Boltz-2 1.58 -> 1.61x, RF3 1.51 -> 1.54x, OB-0 1.49 -> 1.51x (8-bit column); not Helico |
| 4 | Energy as the metric: joules a call for each kernel (power x time under the cap), and the form that draws less wins even at equal time - e4m3 operands, fewer smem round trips, lower-occupancy kernels | the power cap itself | unknown; a 9% clock deficit is on the table | low to measure | TOOL DONE (dev/kbench-power.sh, kb::soak): see the log |
| 5 | Attention weights in 8 bits with the exponential by table (the softmax arithmetic is 43% of flash90K, which is 21% of a fold) | elementwise work | up to ~5% of a fold, default column | accuracy (weights at 3 bits of mantissa), and the 01:24 note found ten plain operations no faster than the special unit | after #1 |
| 6 | The pair's residual stream in 8 bits between sub-layers with the 16-bit pair kept only at block ends | bytes (halves the dominant traffic) | 5%+ if it held | very high: every earlier all-8-bit pair form was the least accurate | last |
| 7 | One kernel for a diffusion step's token transformer at 200-400 tokens (24 blocks, one launch) | launches: the sampler's fixed 0.78 ms a step | ~10% of a fold at 261 tokens, ~1% at 1,044 | high: hand GEMMs lose to the library at size | after #1 |
| 8 | Skip attention tiles whose every weight is exactly zero after the exponential | elementwise work, exact | - | - | DEAD: 0.7% of warp-steps on real operands (dev/af3.md) |
| 9 | Values and row sum in one product (an extra "ones" column of V) | tensor instructions | ~1% (the row-sum product is 1.6% of flash90K) | low | H100A has it (731f257, 162802f); to be taken through the H100 branch |
| 10 | Samples as parallel graph branches (ESMFold2's lanes) for cf-af3's sampler | launches | none: the sampler is already batched and the card is at its cap | - | DEAD (OPUS measured two processes of three samples: slower) |
| 11 | Sparse tensor-core products (mma.sp / wgmma ... sp): 2x the 16-bit rate for an operand with 2:4 structured sparsity (the user's question, 2026-12-13) | arithmetic rate, the 16-bit column | 2x on a stage's products IF its weights can be 2:4 | our operands are dense; an exact split into two 2:4 halves costs the same instructions; pruning weights to 2:4 drops half of each product's terms - an approximation of the MODEL, against the no-skipping rule unless the user allows it | OPEN: a software test (prune one stage's weights 2:4, no new kernel, seed-spread) would settle it in an hour - waiting for the user's word |
| 12 | A precision schedule across the recycles: the first ten passes on far cruder (cheaper) arithmetic than is accepted today, the last pass as it is - every pass and operation still runs | arithmetic rate of 10/11 of the trunk | whatever the cheap forms give: 2:4 sparse products at twice the rate are the candidate | accuracy; needs forms that ARE cheaper | MEASURED 2026-12-13: 10-20% noise a pass is tolerated (dev/af3.md); the 2:4 pruning test is next |

## Log

- 2026-12-13: list written. #3 implemented and in validation. #8 and #10 closed by measurement. Starting #1 with the
  toutg + tin seam (the triangle's outgoing output and incoming input), on the pattern of ESMFold2's triOutIn90K.
- 2026-12-13 night: #3 committed (dev/af3.md has its three rounds and every check).
- 2026-12-13 night, #1 sized before any code. The seam toutg90K + tin90K (the outgoing triangle's output, the incoming
  triangle's input) is 90 + 115 us a pair at 522 tokens, 1,576 pairs a Boltz-2 fold: 12.4% of the fold between them.
  A fused kernel saves one pair read (35 MB), one tile wait and one launch a seam, and the second kernel's operands are
  already in shared memory. ESMFold2's precedent: its triOutIn90K switched off (EF2_FUSE_OUT_IN=0) costs 3.4% of that
  trunk. Estimate here: 25-35 us a seam, 1.5-2% of a fold a seam, four seams a block.
  The constraint is SHARED MEMORY, not arithmetic: tin90K keeps its 512-640-column f16 weight resident (128-160 KB) and
  toutg90K keeps Wout + Wg (64 KB) beside 128 KB of stages - together 320 KB against 227. So the fused form must either
  (a) hold the input weights e4m3 (64 KB: the default column only) with one stage a warpgroup, ~224 KB, or
  (b) stream the weights through a ring as ESMFold2's fused kernels do (both columns, ~1 MB of weight traffic a tile).
  First build: (a), on toutg90K's skeleton with tin90K's product step grafted after the residual, E8 planes as tin90K
  writes them; harness = the two kernels' dumps back to back, byte-compared to toutg90K + tin90K's outputs (the fused
  form must be EXACT against the pair of them). Then (b) for --no-fp8.
- 2026-12-13 night, #4: `dev/kbench-power.sh <harness>` soaks a harness's call for four seconds while nvidia-smi samples
  power and clock. goutTrans90K at 522 tokens, sustained: the f16 form 345.6 us a call (with the pair's reset copy) at
  1,795 MHz and 650 W = 224.6 mJ a call; the e4m3 form 270.6 us at 1,902 MHz = 176.2 mJ (-21.5%). Two lessons: a BURST
  timing (kb::timeUs, ~0.1 s) runs at a higher clock than a fold does - the f16 form reads 321 us in a burst and 346
  sustained - so judge forms by the soak; and at the cap, time a call IS joules a call over ~650 W, so the lighter form
  also lifts the clock for whatever runs beside it.
  Tried under this lens and closed: sleeping between failed barrier checks (`nanosleep` 200 ns and 1,000 ns in
  tr90::barWait): 175.0 / 175.6 / 174.4 mJ a call, level - `mbarrier.try_wait` already blocks in hardware, the waits
  burn nothing worth saving.
- 2026-12-13 night, #1: read both halves of the first seam. An EXACT fused toutg + tin needs the input kernel's f16
  weights (128 KB) beside toutg's 192 KB of stages and weights, so it must be rebuilt on ESMFold2's pattern - a producer
  warpgroup streaming weight slices to two consumer warpgroups in lockstep - not grafted onto toutg90K. That is a new
  ~600-line kernel a seam; started as its own piece of work, nothing built yet.
- 2026-12-13 night, #12: AF3_DRAFT_NOISE (noise after every pass but the last) - AlphaFold 3 keeps its final structure inside
  the seed spread up to 20% of rms a pass at 261 and 522 tokens and breaks at 50%. AF3_DRAFT_SPARSE (weights pruned 2:4
  for every pass but the last, a control, an all-passes arm) is built; results next.
- 2026-12-13 night, #12 / #11: AF3_DRAFT_SPARSE - all trunk weights pruned 2:4 for passes 1-10, the last pass exact:
  AlphaFold 3 stays inside the seed spread at 261 tokens (0.19 A, pLDDT -0.9) and is marginal at 522 (each chain 0.63 A
  against a 0.5-1.2 A spread; seed-spread p = 0.045, pLDDT -0.6); pruned on every pass it is destroyed (pLDDT 85 / 81).
  So sparse products are usable in the early recycles with a slightly gentler schedule. Upside sized at ~6-7% of a fold
  (only weight-operand products can be sparse) for a rebuild of every product kernel with the weight as the sparse A
  operand. Next: one sparse product in a harness, to see whether the instruction delivers twice the rate here.
- 2026-12-13 night, #11: dev/probes/wgmma_sp.cu - the sparse instruction assembles and runs on this card; e4m3 2:4 sparse
  1,657 TFLOPS-equivalent against e4m3 dense 939 and f16 dense 511-782. The weight is the sparse A operand (registers +
  metadata), activations B in shared memory. Next: the pair transition's products rebuilt that way for the early passes.
- 2026-12-14, #11 / #12 CLOSED by the user's rule: a precision schedule across recycles or steps (cruder early passes,
  2:4-pruned weights for passes 1-10) is cheating - every pass and step is the same arithmetic as the baseline's.
  AF3_DRAFT_NOISE / AF3_DRAFT_SPARSE stay research switches, never on in a timed or gated run.
- 2026-12-14, #7 (the sampler as one persistent kernel) CLOSED by measurement. AlphaFold 3 at 261 tokens: the sampler is
  388 of 786 ms, 187 launches a step, 309 ms in kernels and 79 ms between them (2.1 us a launch under the profiler).
  dev/probes/launch_vs_barrier.cu: 168 dependent small kernels in a graph cost 1.03 us a phase; ONE persistent kernel
  whose 132 blocks pass a grid-wide barrier a phase costs 1.03 us a phase - a barrier is a launch. And fusing the
  row-local run between two attentions (out projection, gated add, adaLN, SwiGLU up and down, the next q/k/v) into one
  kernel is bound by weight traffic: 6.5 MB of weights a block of rows, 64 rows a tensor instruction, so 21 blocks x
  6.5 MB = 136 MB a layer (~60 us) against the 51 us the seven kernels take now.
- 2026-12-14, the profile (AlphaFold 3, 5 samples, 11 passes): at 522 tokens flash90K 21%, then twelve kernels at 2-8%;
  at 261 the sampler is half the fold and its kernels sit at the launch floor (tok90K 12.3 us for ~2 us of products,
  q/k/v GEMM 12.0 us AT the f16 tensor rate, 4-5 us for each projection and gated add). No kernel is far from its
  bound and none is a large share: an exact change is single digits each.
- 2026-12-14, host idle time CLOSED by measurement (a per-pass host clock, not kept): on a warm AlphaFold 3 fold the MSA
  draw is 0.5-0.8 ms of host work a pass (the rest of its 27 / 105 ms is waiting for the previous pass), the graph capture
  7-8 ms and it overlaps a running pass; 11 passes x 27.1 ms = 298 of the trunk's 305 ms at 261 tokens. The device is
  never waiting for the host: the "89-94% busy" of --profile is the profiler's own overhead.

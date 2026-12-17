# Same-card peer comparison at 261 tokens

Used ASTRA 28fb5c7f and NEON 0c253fd9 built with each branch's
pinned cpp on the same H100 PCIe. Same prepared 5CAJ A MSA, seed 0,
11 passes and 200 steps × 5 samples. Used dev/astra/bench.py with
--timing-only and three measured ABBA blocks after a warmup block.
These comparisons measure performance only. They do not establish
numerical equivalence between branches.

| Mode | Build | Trunk ms | Diffusion ms | Confidence ms | Total ms |
|---|---|---:|---:|---:|---:|
| Default | ASTRA | 352.85 | 394.40 | 13.90 | 775.85 |
| Default | NEON | 313.45 | 364.60 | 11.45 | 694.05 |
| Half | ASTRA | 402.30 | 474.90 | 16.50 | 902.90 |
| Half | NEON | 369.60 | 430.65 | 13.55 | 819.85 |

In separate CUPTI runs dev/astra/spans.py measured 423 warm
pairformer intervals per mode. Mean microseconds per block follow.
The first interval includes both triangles through the row input
projection. The bridge includes row output and column input.

| Mode | Build | Through row input | Row | Bridge | Column | Transition |
|---|---|---:|---:|---:|---:|---:|
| Default | ASTRA | 256.6 | 68.1 | 63.9 | 67.4 | 73.4 |
| Default | NEON | 206.8 | 69.6 | 48.6 | 71.7 | 67.9 |
| Half | ASTRA | 293.6 | 74.2 | 67.8 | 74.2 | 86.2 |
| Half | NEON | 266.3 | 76.3 | 54.6 | 78.7 | 83.4 |

This makes the projections around attention higher priority here
than optimizing either attention kernel. On NEON, disabling
AF3_PRE_G increased median total by 10.0 and 14.0 ms respectively.
Disabling the available AF3_*HACC switches together cost 2.1 and
16.6 ms. These are separate five-call controls against NEON's own
defaults. Switches can interact and affect multiple kernels.

Two timed warm calls per build after a warmup on the same prepared
MSA complexes from the seven-size grid. Totals in ms.

| Tokens | Mode | ASTRA | NEON | Trunk difference | Diffusion difference |
|---:|---|---:|---:|---:|---:|
| 600 | Default | 3217.50 | 2778.75 | 328.65 | 91.20 |
| 600 | Half | 3698.45 | 3279.40 | 250.05 | 153.45 |
| 1000 | Default | 8419.40 | 7445.80 | 745.10 | 180.85 |
| 1000 | Half | 9652.65 | 9053.20 | 334.40 | 230.00 |

At 600 the default column output plus transition took 534.0 µs
per pairformer block on ASTRA and 341.8 on NEON. Half took
545.0 and 430.2. Disabling AF3_GT3 and AF3_GT3_F16 on NEON added
only 10.0 ms default and 8.0 ms half to the whole trunk. The
difference extends beyond the number of consumer warpgroups.
The two attention intervals together took 1305.2 vs 1178.2 µs
default and 1407.7 vs 1224.9 µs half. The path that wins on 261
does not predict the best choice at 600.

At 1,000, setting AF3_FL_HACC, AF3_FL_PV_HACC, AF3_FL_S16_EF,
AF3_FL_S8_EF and AF3_FL_4X3 to zero on NEON raised warm totals
by 343.90 ms default and 226.35 ms half. Disabling only 4×3 raised
default by 47.45 ms. At 600 the grouped control cost 7.70 and
28.80 ms. These are diagnostic controls with two timed calls each.
Any change in precision still needs independent validation on ASTRA.

Disabling the transition optimizations together tells a different
story at 600. With AF3_GT_OPT, AF3_GT_E8, AF3_GT_HACC, AF3_GT3
and AF3_GT3_F16 all zero, the trunk took 1,920.2 and 2,241.95 ms.
That costs 106.45 and 54.0 ms against NEON defaults. Investigate
the complete transition, including its precision choices and packed
weights. A change to the grid alone leaves most of that opportunity.

Opus 57b41bde on the same PCIe card, with its pinned cpp and
the same input and ABBA protocol. ASTRA was remeasured alongside
Opus to control for clock drift.

| Mode | Build | Trunk ms | Diffusion ms | Confidence ms | Total ms |
|---|---|---:|---:|---:|---:|
| Default | ASTRA | 349.15 | 397.55 | 13.95 | 770.35 |
| Default | Opus | 324.10 | 394.75 | 11.50 | 736.50 |
| Half | ASTRA | 400.75 | 475.15 | 16.40 | 900.25 |
| Half | Opus | 381.60 | 478.35 | 14.05 | 881.20 |

At 261, dev/probes/ops.py resolved all 51,377 NEON and 51,119
Opus launches in separate half runs. No narrow instructions were
found. On this card ASTRA's excess latency was 11.8% and 10.1%
against NEON, 4.6% and 2.2% against Opus. Opus's published SXM
speedups use a separate baseline and a different machine.

### Projection follow-up at 261

Replayed the two pinned binaries with the same 261-token MSA
protocol after df1b88d0 on ASTRA. Mean microseconds between
completions on the pair track across 423 intervals follow. The
middle column combines outgoing triangle output with incoming
triangle input because NEON fuses those operations. Work on the
single track can overlap these intervals.

| Mode and branch | First input | First product | Output + next input | Second product | Into row attention | Into column attention |
|---|---:|---:|---:|---:|---:|---:|
| Default ASTRA | 38.5 | 22.5 | 85.5 | 25.2 | 67.4 | 59.7 |
| Default NEON | 32.3 | 25.9 | 57.1 | 26.5 | 58.6 | 47.4 |
| Half ASTRA | 43.6 | 34.6 | 95.3 | 36.3 | 72.8 | 65.0 |
| Half NEON | 36.0 | 40.7 | 82.9 | 41.5 | 56.6 | 52.6 |

Both of ASTRA's triangle products are already faster at this
length. The biggest default gap is on the intervening projections.
The two projections directly into attention cost an extra 21.1 µs
per block in default and 28.6 µs in half. With 528 pairformer
blocks in the trunk, matching both would save about 11 and 15 ms.

Probed the projection into column attention with FP16 accumulators
only for Q/K/V. Kept residual, gate and bias accumulation in float.
Direct packed stores took 65.95 vs 65.24 µs default and 74.15 vs
74.11 half. Packed scaling and conversion gave 1.002× and 0.996×.
Issuing K and V in one group to overlap with Q stores gave 0.983×
and 0.981×. All three kept residual and bias bytes unchanged. The
useful tensor floor for five 128×128 projections and four bias
columns is 15.1 µs at 371.6 TMAC/s. The smaller accumulator alone
leaves this stage over four times that bound.

Folding the affine LayerNorm into the weights changes the probe
contract. The old kMajor stub assumed that both arms already had
transposed weights. Use the actual pair_tc5.cuh conversion for the
control when comparing against direct packing from raw weights.
After this correction, folding with FP32 accumulators at 261 took
60.89 vs 66.28 µs default and 71.84 vs 74.03 half. Relative L2
errors of the pair and bias outputs on synthetic data were 0.000259
and 0.000524. At 200, times fell from 35.99 to 30.52 µs default
and 40.17 to 34.71 half. These are exploratory kernel results.

### After folding the row and column projections

Repeated the 261-token ABBA comparison above with ASTRA's folded
row path. Kept the same peer binaries for continuity. These are
snapshots, predating NEON 1e9eed7a and Opus 452ae91a. Each pair
has its own ASTRA control to account for clock drift.

| Mode | Build | Trunk ms | Diffusion ms | Confidence ms | Total ms |
|---|---|---:|---:|---:|---:|
| Default | ASTRA | 341.10 | 397.05 | 13.70 | 762.35 |
| Default | NEON 0c253fd9 | 312.90 | 359.50 | 11.30 | 690.15 |
| Half | ASTRA | 392.55 | 475.90 | 16.05 | 894.20 |
| Half | NEON 0c253fd9 | 370.50 | 434.55 | 13.50 | 826.10 |
| Default | ASTRA | 342.80 | 401.00 | 13.50 | 769.90 |
| Default | Opus 57b41bde | 326.85 | 397.85 | 11.60 | 741.70 |
| Half | ASTRA | 393.45 | 477.70 | 16.20 | 895.55 |
| Half | Opus 57b41bde | 382.50 | 482.70 | 14.15 | 886.60 |

ASTRA took 10.5% / 8.2% longer than NEON and 3.8% / 1.0%
longer than Opus. Diffusion alone accounts for 37.55 / 41.35 ms
against NEON. Against Opus the trunk is the biggest difference.
Stage medians exclude other overhead and need not sum to totals.

### After atom aggregation, refreshed peer binaries

ASTRA 348c36d8 and NEON 1e9eed7a on the same PCIe H100 with
each branch's pinned cpp. Warm, 11 passes, 200 steps and five
samples. Three ABBA blocks at 261 and one at 600 and 1000.
The longer inputs are from the seven-size MSA grid. The table
uses median totals in ms. The two right columns give the time
ASTRA spent above NEON for each stage.

| Tokens | Mode | ASTRA | NEON | Trunk difference | Diffusion difference |
|---:|---|---:|---:|---:|---:|
| 261 | Default | 761.90 | 691.50 | 30.40 | 29.55 |
| 261 | Half | 887.50 | 823.30 | 22.60 | 36.75 |
| 600 | Default | 2966.95 | 2723.65 | 156.40 | 73.65 |
| 600 | Half | 3454.00 | 3265.75 | 116.50 | 62.70 |
| 1000 | Default | 8150.75 | 7395.60 | 553.00 | 163.30 |
| 1000 | Half | 9557.60 | 8973.90 | 418.05 | 124.70 |

CUPTI on separate warm 1000-token batch calls. Mean µs across
423 pairformer intervals from the final nine graph replays.
NEON ran streamRows8_4x4K and streamRows16_4x4K. ASTRA ran
queryQuadK and flash90K. The first interval includes both
triangles and the input to row attention.

| Mode and branch | Through row input | Row | Bridge | Column | Transition |
|---|---:|---:|---:|---:|---:|
| Default ASTRA | 3137.2 | 2271.5 | 871.2 | 2287.3 | 1041.5 |
| Default NEON | 2830.9 | 2102.9 | 900.3 | 2127.1 | 945.1 |
| Half ASTRA | 4234.6 | 2468.7 | 987.2 | 2490.2 | 1243.0 |
| Half NEON | 4137.3 | 2336.3 | 980.0 | 2362.3 | 1167.7 |

Together row and column attention cost 328.8 / 260.3 µs extra.
Over 528 pairformer blocks that corresponds to about 174 / 137 ms.
The next largest default gap is the triangle and row input interval
at 306.3 µs. The default bridge was already faster here.

In diffusion, dev/astra/spans.py --diffusion measured 4600 adjacent
token attention completions in each trace. At 1000 tokens the
mean interval was 272.0 vs 241.4 µs default and 308.1 vs 285.7
half. The token attention itself cost 85.7 vs 86.7 and 87.3 vs
89.8 µs. The gap here comes from the projections and normalization
between token attention calls. Raw kernel durations include overlap.

Repeated the 261 comparison against Opus 452ae91a. The PCIe card
ran faster during this ABBA set. Use the paired ASTRA controls.

| Mode | Build | Trunk ms | Diffusion ms | Confidence ms | Total ms |
|---|---|---:|---:|---:|---:|
| Default | ASTRA | 332.20 | 380.50 | 13.45 | 738.80 |
| Default | Opus | 315.25 | 384.10 | 11.20 | 717.60 |
| Half | ASTRA | 386.60 | 462.45 | 15.40 | 873.25 |
| Half | Opus | 377.35 | 474.05 | 13.65 | 870.75 |

ASTRA took 3.0% / 0.3% longer than Opus. In half, diffusion saved
11.35–12.20 ms across the three blocks while the trunk cost
7.40–9.80 ms. Against NEON, ASTRA took 10.2% / 7.8% longer.
These results compare latency only.

At 261, half audits resolved all 51,377 NEON and 51,119 Opus
launches with no narrow instructions. In default, LF_E8_SAT=1 on
NEON flagged 8 of 9,621,504,000 bytes at the ceiling in the gated
denoiser transition (down8Scale). Reproduced at seed 0 without
the instruction tracer. ASTRA did not flag clipping. This is a
scale diagnostic and does not establish an accuracy difference.

### After shifted softmax, aligned triangle inputs and one-wave projections

Repeated the comparison with the same NEON 1e9eed7a executable on
the same H100 PCIe. NEON has since advanced to 89061c9f. These
numbers track a fixed control. One warmup ABBA, one timed ABBA,
five samples, 200 steps, 11 passes and the same prepared MSA grids.
Differences are ASTRA minus NEON, based on paired median times.

| Tokens | Mode | ASTRA ms | NEON ms | Trunk gap ms | Diffusion gap ms | Total gap before | Total gap now |
|---:|---|---:|---:|---:|---:|---:|---:|
| 600 | Default | 2930.40 | 2750.50 | 92.00 | 75.70 | 8.9% | 6.5% |
| 600 | Half | 3415.60 | 3278.35 | 64.95 | 63.90 | 5.8% | 4.2% |
| 1000 | Default | 7974.35 | 7397.15 | 374.85 | 163.05 | 10.2% | 7.8% |
| 1000 | Half | 9292.40 | 8967.90 | 178.10 | 116.15 | 6.5% | 3.6% |

At 1000 the trunk gap shrank by 178 ms default and 240 ms half.
The diffusion gap changed by less than 9 ms in either mode.
The same-card measurements isolate latency. They do not compare
accuracy across branches.

### Refreshed peer controls at 261

ASTRA 67e7d111 on H100 PCIe, three timed ABBA blocks after a
warmup ABBA per peer and mode. Each build used its pinned cpp.
Same 261-token 5CAJ A MSA, seed 0, 11 passes, 200 steps and
five samples. Median warm latencies in ms. The linear triangle
approximation starts at 577 and leaves this path unchanged.

| Mode | Build | Trunk | Diffusion | Confidence | Total |
|---|---|---:|---:|---:|---:|
| Default | ASTRA | 339.95 | 386.55 | 13.50 | 755.40 |
| Default | NEON 89061c9f | 310.05 | 357.25 | 11.30 | 685.70 |
| Half | ASTRA | 390.25 | 468.15 | 15.85 | 884.90 |
| Half | NEON 89061c9f | 367.65 | 432.20 | 13.55 | 821.20 |
| Default | ASTRA | 340.90 | 391.35 | 13.45 | 757.70 |
| Default | Opus c2e089ff | 326.15 | 396.75 | 11.65 | 740.35 |
| Half | ASTRA | 390.25 | 465.95 | 16.10 | 881.60 |
| Half | Opus c2e089ff | 382.25 | 478.20 | 14.20 | 880.35 |

ASTRA took 10.2% / 7.8% longer than NEON and 2.3% / 0.14%
longer than Opus. The half difference against Opus is too small
to resolve reliably. NEON saved 29.3 / 35.95 ms in diffusion
and 29.9 / 22.6 ms in the trunk. Stage medians can differ from
the total by overhead and median ordering.

Separate CUPTI batch traces show smaller intervals for token
attention and atom QKV on NEON. Tracing inflated the intervals
ending at augmentAndPreCopyStepK on NEON by enough to reverse the
overall diffusion ranking. Use the untraced paired calls above
for the gap. This comparison measures speed only.

### After five-sample atom projection sharing

Repeated the 261-token warm comparison using ASTRA 6f1d609c
and NEON 89061c9f on the 350 W H100 PCIe. Same prepared 5CAJ A
MSA, 11 passes, 200 steps, five samples. One warmup ABBA then
three measured ABBA blocks in each mode. Stage and total medians
are computed independently. These are latency comparisons only.

| Mode | Build | Trunk ms | Diffusion ms | Confidence ms | Total ms |
|---|---|---:|---:|---:|---:|
| Default | ASTRA | 338.95 | 384.30 | 13.80 | 763.20 |
| Default | NEON | 311.20 | 357.25 | 12.20 | 698.25 |
| Half | ASTRA | 388.90 | 465.60 | 16.00 | 885.20 |
| Half | NEON | 371.15 | 432.60 | 13.60 | 824.90 |

ASTRA took 9.30% longer in default and 7.31% longer in half.
NEON saved 65.80, 66.55 and 69.70 ms per paired block in default
and 57.20, 54.50 and 61.65 ms in half. The largest half difference
is in diffusion at 33 ms. The two main stages contribute about
equally to the default gap.

### Seven-size sweep on the same PCIe card

Compared ASTRA 6f1d609c and NEON 89061c9f default mode with the
same cached 28175e1 reference. The prepared input hashes match
for all seven sizes. Each binary ran a warmup and two timed
forwards per size. These are separate sweeps, so differences
include session variation. Positive gaps are milliseconds longer
for ASTRA. The reference and both builds used 11 trunk passes,
five samples, and 200 diffusion steps.

| Tokens | ASTRA ms | NEON ms | Trunk gap ms | Diffusion gap ms |
|---:|---:|---:|---:|---:|
| 200 | 585.65 | 512.60 | 23.95 | 49.55 |
| 400 | 1498.70 | 1392.15 | 17.50 | 84.20 |
| 600 | 2880.75 | 2670.05 | 110.55 | 89.10 |
| 800 | 4916.20 | 4611.05 | 169.50 | 117.50 |
| 1000 | 7738.35 | 7130.45 | 389.95 | 187.05 |
| 1200 | 11357.80 | 10823.15 | 433.10 | 68.25 |
| 1400 | 17443.85 | 14800.65 | 2374.45 | 153.15 |

The geometric mean speedups are 1.89597× and 2.07789×. ASTRA
takes 9.60% longer by geometric mean. At 200 and 400 diffusion
contributes the largest difference. At 1400 the trunk contributes
90% of the difference. The FP8 dispatch changes above 1280 on
ASTRA, so compare both sides of that boundary.

### Where the 1400 default gap comes from

Two forward calls per binary under CUPTI, same 11 passes and
200 steps × 5 samples. Used dev/astra/spans.py on the second
call. Times in µs average 423 interior pairformer intervals over
the last nine graph replays. The transition column includes the
column output. The bridge includes row output and column input.

| Build | Through row input | Row | Bridge | Column | Transition | Whole block |
|---|---:|---:|---:|---:|---:|---:|
| ASTRA 6f1d609c | 6562.1 | 6102.6 | 1701.2 | 6154.0 | 2011.1 | 22531.0 |
| NEON 89061c9f | 5753.7 | 4758.0 | 1800.6 | 4806.8 | 1867.5 | 18988.8 |

The two attention intervals save 2691.8 µs per block for NEON,
76.0% of its 3542.2 µs advantage. The trace shows 2368 launches
of queryQuadK on ASTRA and of streamRows8_4x4K on NEON across
the two calls. The ASTRA bridge is 99.4 µs faster. Test the
four-row attention schedule with the existing bridge. The
older 1400 rejection in dev/af3.md predates the packed exponential.

The completed seven-size half sweep gave 1.62826× for ASTRA and
1.73266× for NEON. In a separate same-card 261-token ABBA against
WARP fcf5297f, ASTRA 6f1d609c took 748.40 vs 733.60 ms default
and 883.30 vs 887.70 ms half. This predates the AF3 `--approx`
switch. Keep the historical packed attention results separate from
the unflagged hardware exponential going forward.

WARP fcf5297f on this same PCIe H100 reached 2.02055× default
and 1.67495× half over the seven sizes. Relative to WARP, the
historical ASTRA build took 6.57% longer default and 2.87% longer
half by geometric mean. The 261-token difference understates this gap.

## Short diffusion controls on NEON 5fb4edd1

At 200 tokens, compare fresh resident processes on the same 114-SM
H100 PCIe using the same prepared seven-size input, seed 0, ten
recycles, 200 diffusion steps and five samples. Both arms use the
same X92 executable without `--approx`. A is the default in each
pair. B sets the indicated environment variables. After one warmup
block, measure three blocks for token attention and two for each
other control. Use BAAB in 8-bit and ABBA in 16-bit. The table
gives median diffusion times in ms. The last column counts changed
files out of 19 in 8-bit and 16-bit respectively.

| B control | 8-bit A | 8-bit B | 16-bit A | 16-bit B | Changed |
|---|---:|---:|---:|---:|---:|
| `AF3_TOK_R4_200=0 AF3_TOK_R2=0` | 300.95 | 313.25 | 356.00 | 361.10 | 0 / 0 |
| `AF3_TOK_R4_200=0` | 301.80 | 304.60 | 356.05 | 354.40 | 0 / 0 |
| `AF3_ATOM_PDL=0` | 300.30 | 302.65 | 353.70 | 356.10 | 0 / 0 |
| `AF3_PRE_G=0` | 300.80 | 308.15 | 355.40 | 360.80 | 19 / 16 |

Separate CUPTI traces verified the switch from `tok90R4OneWaveK`
to `tok90K<1,2,4,...>` in the first control and `tok90R2SingleK`
in the second, in both precisions. Use unprofiled elapsed times for
comparison. The conditional graph trace has extra kernel records.
The four-query schedule won all three 8-bit blocks against both
alternatives. Against two queries in 16-bit, the total medians
were within 0.2 ms. Disabling precomputed conditioning changed
outputs, so treat that row as a timing comparison only. The rows
share work and their differences cannot be added.

## Seven lengths on the same H100 PCIe

Compare ASTRA 319f08c6 and NEON 5fb4edd1 (X92) on 114 SMs at
350 W using CUDA 12.8. Both used the same prepared inputs at
200-token increments through 1,400, with 1,024 MSA rows, ten
recycles, 200 diffusion steps, five samples and seed 0. Take the
median of resident calls two and three. These were separate sweeps.
Input hashes matched across all builds. Each candidate used one
binary across both precisions and both approximation settings.

Divide the same 28175e1d default warm time by each candidate time
at each length and take the geometric mean. The last column uses
ASTRA time divided by NEON time. Each branch controls its own
approximations. These ratios measure speed only.

| Mode | ASTRA | NEON X92 | NEON speedup over ASTRA |
|---|---:|---:|---:|
| 8b | 1.85236× | 2.01322× | 1.08684× |
| 16b | 1.58354× | 1.69599× | 1.07101× |
| Approx-8b | 1.93362× | 2.17262× | 1.12360× |
| Approx-16b | 1.63408× | 1.79523× | 1.09862× |

At 400 tokens the 8-bit default trunk times differ by just 0.2 ms.
Diffusion accounts for 84.4 ms of the 91.05 ms difference. At 1,400
the trunk accounts for 887.35 ms of the 1,256.05 ms difference.
The table shows totals and stage differences in ms. A positive
difference means ASTRA took longer. Totals include time outside
the three stages.

| Tokens | Mode | ASTRA | NEON X92 | Trunk difference | Diffusion difference | Confidence difference |
|---:|---|---:|---:|---:|---:|---:|
| 200 | 8b | 586.30 | 503.30 | 21.55 | 53.65 | 1.95 |
| 200 | 16b | 677.65 | 588.40 | 25.35 | 56.90 | 1.40 |
| 200 | Approx-8b | 581.65 | 499.20 | 21.95 | 52.95 | 2.05 |
| 200 | Approx-16b | 677.20 | 580.60 | 30.20 | 59.30 | 1.65 |
| 400 | 8b | 1501.80 | 1410.75 | 0.20 | 84.40 | 2.25 |
| 400 | 16b | 1790.50 | 1636.65 | 17.35 | 128.20 | 1.45 |
| 400 | Approx-8b | 1488.15 | 1346.65 | 55.05 | 77.65 | 4.50 |
| 400 | Approx-16b | 1757.90 | 1585.95 | 63.00 | 100.30 | 4.90 |
| 1400 | 8b | 17074.50 | 15818.45 | 887.35 | 240.50 | 67.95 |
| 1400 | 16b | 20096.80 | 19039.55 | 685.95 | 250.65 | 60.25 |
| 1400 | Approx-8b | 15908.55 | 13978.95 | 1547.65 | 233.30 | 88.85 |
| 1400 | Approx-16b | 19467.45 | 17365.05 | 1707.10 | 246.95 | 89.80 |

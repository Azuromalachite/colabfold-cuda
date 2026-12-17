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

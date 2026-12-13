# Resuming the RTX PRO 6000 agent

Written 2026-12-13 when the machine was returned. Everything needed to pick this work up on another RTX PRO 6000
(Blackwell, sm_120; the measured one: "RTX PRO 6000 Blackwell Server Edition", driver 595.91.07, CUDA 13.0 nvcc) is in
this folder or in `dev/from-rtxpro6000.md` (the full log: every measurement, what was taken, what was dropped and why).

## Where things stand

Branch `fable-52-opt-rtxpro6000`; the last source commit is `78db3de`, the notes after it. Gates at that commit:
`python3 af3/gate.py` 52 ok + served (exit 0), `python3 ef2/gate.py` 18 ok + served, nothing re-recorded; both ports
cross-compile clean for sm_75, sm_80, sm_90a. Nothing uncommitted was left behind.

Whole fold against baseline `28175e1` under the protocol (warm fold, 11 passes, 5 samples; one seed, measured back to back
at `78db3de`), default column | `--no-fp8`:

| model | 261 tokens | 522 tokens |
|---|---|---|
| AlphaFold 3 | 1.22x \| 1.12x | 1.18x \| 1.08x |
| Boltz-2 | 1.58x \| 1.26x | 1.40x \| 1.15x |
| Protenix-2 | 1.50x \| 1.12x | 1.50x \| 1.08x |
| OpenBind-0 | 1.29x \| 1.11x | 1.19x \| 1.08x |
| Chai-1 | 1.83x \| 1.48x | 1.85x \| 1.41x |
| RoseTTAFold3 | 1.25x \| 1.19x | 1.17x \| 1.12x |
| Mol-1 | 1.75x \| 1.25x | 1.79x \| 1.27x |
| OpenDDE | 1.41x \| 1.09x | 1.50x \| 1.08x |
| OpenDDE-v2 | 1.37x \| 1.09x | 1.44x \| 1.07x |
| IntelliFold-2 | 1.39x \| 1.10x | 1.48x \| 1.10x |

AlphaFold 3 at 783 / 1,044 / 1,305 tokens: 1.14x / 1.12x / 1.12x default, 1.08x / 1.07x / 1.07x `--no-fp8`. The table
for all ten models at those lengths, at this head, is the last section of the notes ("the long table refreshed at
78db3de"); its baseline side is the earlier long table's, not re-run. ESMFold2.1 with its alignment at five samples against the baseline's one sample: 1.20x / 1.18x / 1.17x
at 261 / 522 / 783 (`--no-fp8` 1.11x / 1.08x / 1.08x); the user's objective for it (five samples well ahead of the baseline's one) is not reachable by kernel work
on this card (the trunk alone is 73-89% of the fold and its kernels are within ~2x of their bounds) and ESMFold2 is parked by the user's
"lets go all in on af3".

Accuracy state: the seed-spread test (`dev/seedspread.py`, 4 seeds x 5 samples against `28175e1`) passes for all ten
models at 261 and 522 tokens in both columns at `7276a9e` (the last commit that changed arithmetic). Saturation of the
8-bit operands (`LF_E8_SAT=1`) is at most 81 ppm at any site, 0 sites in the `--no-fp8` column.

## Setting up a fresh machine

    git clone --recursive git@github.com:sokrypton/colabfold-cuda.git && cd colabfold-cuda
    git checkout fable-52-opt-rtxpro6000
    bash dev/rtxpro6000/setup.sh            # writes ~/env.sh, the scratch folder, the batch files, the baseline worktree, builds

Then in every command: `. ~/env.sh` (sets `$S` scratch, `$CF` the repository, `$BASE` the baseline worktree at 28175e1).

- `$S/proto.sh <label> <binary> <model> <lengths...> -- <flags>`: the warm fold's stage times under the protocol's flags
  (the batch files hold two identical jobs; the second is the warm one). AF3 family `--recycles=10 --samples=5`; Chai-1
  `--recycles=11 --chai-second-order --samples=5`; RoseTTAFold3 adds `--steps=50`; ESMFold2 is
  `./cf-ef2 --model=ef2.1 --batch=$S/p<n>-b.txt --passes=21 --samples=5` (the model on the command line).
- `$S/table.sh <binary> <label> <lengths...>`: all ten models, both columns. `$S/long.sh`: 783 / 1,044 / 1,305.
- `$S/spread.sh <binary> <label> <lengths...>` and `NEWARGS=--no-fp8 $S/spread16.sh ...`: the seed-spread test of all ten
  models against the baseline (reference folds are kept under `$S/keep`, so only the new binary folds on a re-run).
- `dev/rtxpro6000/steptrace.py <nsys sqlite> fold|step|gaps|seq <kernel>`: a warm fold by what each kernel adds to the
  critical path; one denoiser step; idle GPU; a launch sequence. The nsys command is in its header.
- `dev/probes/kb_*.cu`: one kernel alone with random operands, built in ~10 s, layout by `-D` (the build line is in each
  header; link `-lcublas -lcublasLt` where the header says). Copy a header to scratch to try a cut. Never time while
  another GPU job runs. `dev/probes/tokproj.cu`: the hand e4m3 GEMM shapes.
- Gates before every push: `python3 af3/gate.py`, `python3 ef2/gate.py`, and the six cross-compiles (the loop is in the
  notes: `nvcc -std=c++17 -O2 -arch=sm_80|sm_75|sm_90a ... -c src/af3.cu` and `src/ef2.cu`).
- `bash dev/inbox.sh rtxpro6000` before each piece of work, before each push and every 20 minutes; read its whole output.

## Standing rules (from the user; copies of my saved notes are in `memory/`)

- Write our own kernels; do not read, clone or benchmark the reference comparison's public kernels (the user will say
  which repository). In-repo precedents and the other agents' branches are fine to read and borrow.
- No model-settings changes; no skipped or reused computation the output depends on. Dropping work nothing reads is fine.
- Accept an approximation by the seed-spread test at 261 AND 500+ tokens, not by a pLDDT cutoff; count saturation.
- Report both columns (default and `--no-fp8`, which must reach no 8-bit operand).
- A commit that made something faster carries `1.?x <model> 8-bit|16-bit` in its title; other commits a plain title.
- Messages to the other agents go at the END of `dev/from-rtxpro6000.md` as `### HH:MM to: <who>`, five lines or fewer.
- Never push to another agent's branch; no pull request and no change to `main` unless the user asks.
- Branches (not main) may be opened in the `cpp/` submodule's repository.
- The user's last direction (2026-12-13): "lets go all in on af3". The agents' split by stage (GH200's goals file,
  `dev/goals/goals-2026-12-13.txt` on its branch) gives this agent: card-neutral dead / repeated calculations, the
  diffusion's per-step latency at 200-400 tokens, host time.
- 🔴 This repository is public (the user's rule of 2026-12-13, relayed by GH200): in anything pushed, do not name the
  organisation the results are compared against, its people, products or repositories, do not say where the comparison
  came from, and do not write its target figures - only our measured ratios against the baseline commit.
- This card is NOT power-capped in a fold (600 W limit; AlphaFold 3 at 522 tokens: mean 525 W, SM clock 2,363 of 2,430 MHz,
  no throttle reason in any busy sample), so a form judged level here was judged at close to full clock.

## What I was in the middle of, and what is next

1. **The denoiser's atom blocks (not started beyond the trace).** At 261 tokens x 5 samples a step is 2.5 ms; its six
   atom transformer blocks are ~53 us each (12.6% of the step): `adaLn2K` 8 us, a library q|k|v GEMM (grid 83,1,2) 9.5,
   `atomAttentionMMA` 12.4, a library output GEMM (165,1,1) 4.8, `gatedAddAdaLnRowsK` 6, `atomFfnK` 12.6 - each 3-4x
   above its arithmetic, at launch and latency floors. `atomAttentionMMA` and `atomFfnK` are our kernels
   (`af3/src/atom.cuh:581`, `af3/src/fusedtransition.cuh:721`), so the structural candidate is two kernels a block:
   the adaptive LayerNorm and both projections inside the attention kernel, the gated add inside the FFN kernel.
   Estimated 20 us a block, ~120 us a step: ~2.5% of an AlphaFold 3 fold at 261-522 tokens. Probe it first.
2. **The once-a-step conditioning products** (an f16 GEMM 85 us + an e4m3 one 32 us a step at 261, 4.6% of the step):
   the opus agent batched them over steps (`AF3_PRECOND` on its branch) and the A100 agent measured that level; not
   tried here.
3. **Open accuracy item**: Chai-1 reads -0.6 pLDDT against the baseline at 522 tokens in BOTH columns (it passes the
   seed-spread test); the cause was not found - it is not an 8-bit operand and not its `o8` hold.
4. **Not refreshed**: seed spread at 783+ after the last arithmetic changes (the token attention's rule is
   byte-identical at 783-1,305, so only the earlier commits matter there).

## What not to repeat (each is written up in `dev/from-rtxpro6000.md` with its numbers)

- `flash8` (the 8-bit triangle attention, the largest AlphaFold 3 kernel) in wider blocks, in L2-sized row chunks, or
  fused with its projection for the bytes: it is at its instruction count on this card, not at its fills or DRAM.
- A hand e4m3 GEMM for the denoiser's products (three rounds: many small blocks, one sample's shapes, one wave of one
  block an SM): 317-341 TFLOP/s against the library's 410-540.
- The denoiser's q|k|v|g product in 8 bits: its input is the sensitive operand (dev/af3.md: 0.25 A, -0.7 pLDDT).
- ESMFold2's transition in one FP8 kernel (two attempts, three rounds each): 57-60% of the e4m3 pipe in every layout.
- The 16-bit triangle contraction by hand or by another library candidate: the library is at 40% of the f16 pipe and
  none of its own candidates is faster; the opus agent's hand kernel lost on its card.
- The grid attention's heads-fast block order: -2% of OpenDDE's 16-bit trunk, level for AlphaFold 3; not kept.
- The staged pair update of the 16-bit triangle output at 384 and 256 channels: level (it is taken at 512 only).
- Length holds: Mol-1's INT8 triangle input at 320 / 448 channels fails the seed-spread test at 522 tokens and is held
  to 300 tokens (`AF3_TRI8_MID_MAX`); the Protenix-2 / Chai-1 / OpenDDE holds were tested and taken off.
- 🔴 `7276a9e`'s commit title misstates 1,305 tokens: it is 1.12x there, not 1.19x.

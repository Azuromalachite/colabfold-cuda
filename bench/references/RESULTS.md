# Fastest-reference re-timing (Anthropic uplifting kit f4f62fa, route C venvs), 512 tokens, 1 seq, 4 passes, 200 steps, 1 sample
| model | GPU | arm | warm fold s | end-to-end s (compile cache warm) | notes |
|---|---|---|---|---|---|
| Boltz-2 | A100 | stock (kit env, cuEq on) | 16.31 (1st) | - | page own 14.97 / 57.6 |
| Boltz-2 | A100 | kit exact | 9.23 | - | |
| Boltz-2 | A100 | kit fast | 3.49 | 29.7 | 28/28 levers on |
| Boltz-2 | GH200 | stock (kit env, cuEq on) | 14.18 (2nd) | - | page own 12.13 / 30.4 |
| Boltz-2 | GH200 | kit exact | 4.51 | - | |
| Boltz-2 | GH200 | kit fast | 1.53 | 15.5 | all levers on |
| Chai-1 | A100 | stock (kit env), 1st fold of a process | 75.5-80.2 | 104-108 | page own 50.42 (2nd fold) / 100.8 |
| Chai-1 | A100 | kit exact | 19.10 | - | |
| Chai-1 | A100 | kit fast (eager step) | 10.40 | 68.0 | compiled lever skipped: no cc80 AOTI packages |
| Chai-1 | A100 | kit fast + `run.sh warm` AOTI packages | 10.38 | 68.2-68.8 | compiled on; same time |
| Chai-1 | GH200 | stock (kit env), 1st fold | 43.98-44.36 | 56.0-56.5 | page own 23.69 / 52.5 |
| Chai-1 | GH200 | kit fast (x86-only sm90a .so missing) | 17.17 | 56.4-57.6 | PROVISIONAL: rebuilding kit kernels for aarch64 |
| Chai-1 | GH200 | kit exact | FAILED | - | flash_transition_sm90a.so x86-only; rebuilding |
| Boltz-2 | GH200 | kit fast (ARM-built sm90a kernels) | 1.43 | - | |
| Boltz-2 | GH200 | kit exact (ARM-built kernels) | 4.56 | - | |
| Chai-1 | GH200 | kit exact (ARM-built kernels) | 8.02 | - | |
| Chai-1 | GH200 | kit fast (ARM kernels; compiled step failed: gcc 11 lacks armv9 -march) | 14.08 | 54.9-55.1 | re-running with g++-12 |
| IntelliFold-2 | A100 | own PyTorch + fast_layernorm + DeepSpeed evo attention (both built/loaded) | 100.88 | first fold 615.8 | page own 113.1 |
| Chai-1 | A100 | kit fast + 1-sample AOTI package (compile=on:aoti) | 9.42 | 67.4-67.7 | FINAL A100 kit row; 5-sample warm packages never matched 1-sample folds |
| Chai-1 | GH200 | kit fast, ARM kernels, g++-12, dynamo compile per process | 3.76 | 93.3-95.1 | AOTI 1-sample packages next |
| RF3 | A100 | own code + cuEquivariance 0.14 (SHOULD_USE_CUEQUIVARIANCE=True) | 23.48 | 105.1 process (2 folds) | page own 35.18 |
| RF3 | A100 | kit fast (same harness: validation_step timer) | 3.13 | 100.0 process (2 folds) | fpf_tg skipped probe_zero:fpf_v2 - check |
| RF3 | A100 | kit exact | 7.06 | 97.8 process | |
| OpenDDE v1 | A100 | own 1.1.0 + cuEq trimul/triatt + fast_layernorm (built, loaded) + bf16 | 25.97 | 157.9 process (2 folds) | page own 27.4 (had LAYERNORM_TYPE=torch); OpenDDE-Kernel is v2-only per its docs |
| Chai-1 | GH200 | kit fast + 1-sample AOTI (ARM kernels, g++-12) | 3.99 | 39.9-40.0 | FINAL GH200 kit row |
| RF3 | GH200 | kit fast | 2.14 | 54.1 process (2 folds) | fpf_xln, fpf_tg, confhoist skipped probe_zero - check |
| OpenDDE v1 | A100 | kit fast (1.1.1) | 10.79 | - | |
| OpenDDE v1 | A100 | kit exact | 15.17 | - | |
| OpenDDE v1 | A100 | kit off = stock 1.1.1 + bf16 + fast_layernorm | 26.76 | - | agrees with own 25.97 |
| RF3 | GH200 | kit exact | 4.04 | 37.1 process | |
| RF3 | A100 | stock at kit pin (foundry 4010e3e2) + cuEq 0.11.1, SHOULD_USE_CUEQUIVARIANCE=True | 23.27 | 108.4 process | |
| RF3 | GH200 | stock at kit pin + cuEq 0.11.1 (ARM), flag True | 20.20 | 61.7 process | page own 23.16 |
| OpenDDE v1 | GH200 | kit off = stock 1.1.1 + cuEq (sitecustomize: OpenDDE's x86-only check) + fast_layernorm + bf16; KERNELS cueq engaged | 18.95 | - | page own 23.85 (PyTorch triangle kernels) |
| OpenDDE v1 | GH200 | kit fast | 5.32 | - | |
| OpenDDE v1 | GH200 | kit exact | 9.62 | - | exits rc=3 after both folds - check |
| Mol-1 | A100 | own env, default (cuEq/cuEq) + fused LayerNorm + bf16 | 18.87 | 403.5 process (incl. LN build) | page own 19.31 |
| Mol-1 | A100 | own env, flashpairformer/triattention | FAILED | - | opt_core TMK3 tile assertion (C % BK) on sm80; NVIDIA saw the same on H100 |
| Chai-1 | GH200 | own: stock chai-lab 0.6.1 (kit env, kit not engaged), chai_fair.py | 23.05 | - | page own 23.69 |
| Mol-1 | A100 | own env, cuEq trimul + triattention + fused LN + bf16 | 18.18 | 172.7 process | |
| Mol-1 | A100 | own env, cuEq/cuEq + TF32 | 18.49 | 163.5 process | |
| Mol-1 | A100 | own env, cuEq trimul + triattention + TF32 | 17.69 | 160.8 process | best working arm so far |
| IntelliFold-2 | GH200 | own PyTorch + fast_layernorm + DeepSpeed evo attention (both built/loaded; native aarch64 env, torch 2.6.0+cu126) | 81.79 | first fold 418.1 | page own 83.98 |
| Mol-1 | A100 | own env, flashpairformer (tile fix) + triattention | 15.72 | 158.7 process | |
| Mol-1 | A100 | own env, flashpairformer (tile fix) + triattention + TF32 | 15.29 | 156.5 process | FINAL A100 own row |
| OpenFold3 (OpenBind-0) | A100 | own 0.5.0 stock (Triton triangle kernels), kit env | 18.89 | 85.5 process | page own 18.8 |
| OpenFold3 (OpenBind-0) | A100 | own + use_cueq_triangle_kernels (cuEq kernels seen in log) | 16.57 | 72.5 process | best own arm |
| OpenFold3 (OpenBind-0) | A100 | own + cuEq + use_deepspeed_evo_attention | 16.83 | 69.2 process | |
| Mol-1 | GH200 | own env (cuEq installed past the x86-only marker), default + fused LN | 14.68 | 236.4 process (incl. LN build) | page own 13.42 (unknown setup) |
| Mol-1 | GH200 | own env, cuEq trimul + triattention + TF32 | 13.81 | 97.9 process | |
| Mol-1 | GH200 | own env, flashpairformer (tile fix) + triattention | 13.30 | 85.3 process | |
| Mol-1 | GH200 | own env, flashpairformer (tile fix) + triattention + TF32 | 12.12 | 80.8 process | FINAL GH200 own row |
| OpenFold3 (OpenBind-0) | A100 | kit fast (OPENFOLD3_OB0_OPT=fast on run_openfold predict, same harness) | 3.14 | 79.1 process | |
| OpenFold3 (OpenBind-0) | A100 | kit exact | 14.31 | 63.9 process | cuda_graphs off: graph_gate n_tok_unknown - check |
| OpenFold3 (OpenBind-0) | GH200 | own stock (Triton), kit env (Intel x86-only libs omitted on ARM) | 17.10 | 59.1 process | page own 14.6 |
| OpenFold3 (OpenBind-0) | GH200 | own + cuEq | 15.94 | 53.9 process | |
| OpenFold3 (OpenBind-0) | GH200 | own + cuEq + DeepSpeed evo attention | 14.87 | 49.5 process | best own arm |
| OpenFold3 (OpenBind-0) | GH200 | kit fast | 1.79 | 59.1 process | alloc_expandable skipped (unavailable) |
| OpenFold3 (OpenBind-0) | GH200 | kit exact | 13.30 | 48.4 process | cuda_graphs off: n_tok_unknown |
| AlphaFold2 (ColabFold kit) | A100 | kit fast (colabfold 1.6.1, alphafold2_ptm model_1, 4 passes) | 2.52 | first query 75.6 | all 9 levers ACTIVE |
| AlphaFold2 (ColabFold kit) | A100 | kit exact | 8.32 | first query 75.4 | |
| AlphaFold2 (ColabFold kit) | A100 | kit off = stock ColabFold 1.6.1 | 9.64 | first query 85.1 | page ColabFold (JAX) 1.6.3 = 7.61 |
| AlphaFold2 (ColabFold kit) | GH200 | PARKED (user: revisit later) | - | - | lock's tensorflow_cpu has no aarch64 wheel; tensorflow of the same version does |
| ESMFold2.1 | A100 | esm 3.5.1, backend fast (control) | 3.11 | - | page own 3.158 |
| ESMFold2.1 | A100 | esm 3.5.1, fast + ESMFOLD2_BF16_DIT_GEMM=1 | 3.01 | - | |
| ESMFold2.1 | A100 | torch.compile + fast | FAILED | - | esm: "torch.compile does not stack with the fused Triton kernels"; compile arms re-run on backend None |
| OpenFold3 training | GH200 | already measured 2026-12 (cmp-*.txt): plain 384/640 = 6.10/15.48 s (the page's), cueq+tf32 4.70/8.05, cueq+compile 3.86 (384) / OOM (640), 768 OOM in all | - | - | fastest that fits: 3.86 (384), 8.05 (640) |
| ESMFold2.1 | A100 | torch.compile on backend None | FAILED | - | Inductor: PendingUnbackedSymbolNotFound inside esm (torch 2.11) - compile unusable on this stack; own row = fast + BF16_DIT_GEMM 3.01 |
| (sanity) | A100 | backbone of each kit-fast/own-fast output (ca_check.py): CA-CA 3.76-3.83 A everywhere | - | - | RF3 kit fast closest non-adjacent CA 1.54 A, but RF3 stock at the kit pin 2.27 A on this input too; RF3 kit exact == stock (identical stats) |
| (careful) | GH200 | OpenDDE kit exact rc=3 | - | - | kit refuses a PARTIAL row: fpf_trimul_exact not vouched on GH200 + torch cu128 (served cuEq instead); exact only, fast unaffected |
| (careful) | both | RF3 kit fpf_tg / fpf_xln / confhoist probe_zero | - | - | selected but never fired in our harness - re-check through the kit's own run.sh pred |
| RF3 | A100 | e2e own stock+cuEq / kit fast | - | 62.6 / 45.8 | ours 2.51 (today) |
| RF3 | both | fpf_tg (and warm, prefetch) skipped probe_zero also through the kit's own run.sh pred | - | - | inherent to the kit at this input, not the harness |
| OpenDDE v1 | A100 | e2e own (1.1.0 fastLN cueq) / kit off / kit fast | - | 50.6 / 54.5 / 39.9 | ours 7.14 (today) |
| Mol-1 | A100 | e2e own fpf_tf32 | - | 142.3 | ours 6.52 (today) |
| IntelliFold-2 | A100 | e2e own fastLN+DeepSpeed (2nd process; 1st 629.5 built the kernels) | - | 127.8 | ours 8.77 (today) |
| OpenFold3 | A100 | e2e own cueq (two runs: 51.7, 64.6 - take the faster) / kit fast | - | 51.7 / 38.1 | ours 2.49 (today) |
| OpenFold3 lengths | A100 | own --cueq (--cueq --ds): 256 15.31 (15.13), 512 32.61 (33.01), 1024 107.20 (107.04), 2048 OOM (OOM) | - | - | page 15.9 / 35.9 / 124.1 / OOM |
| ours (cf-af3 main) | A100 | warm / e2e: boltz2 2.079/2.86, chai1 2.257/3.29, if2 7.962/8.75, rf3 1.746/2.50, opendde 6.301/7.14, mol1 5.694/6.52, openbind0 1.737/2.49 | - | - | 2026-12-09 |

### Matched settings, audited 2026-12-09 (every row: 4 trunk passes, 200 steps, 1 sample, single sequence, 512 tokens)
Each model's own loop, read in its source: Boltz-2 `range(recycling_steps + 1)` at 3; OpenDDE v1.1.0 and Mol-1
`range(N_cycle)` at 4; IntelliFold-2 `recycling_iters + 1` at 3; OpenFold3 `num_recycles + 1` at 3; RF3
`range(n_recycles)` at 4; chai-lab `range(num_trunk_recycles)` at 4 (two-call sampler); esm ESMFold2.1
`range(num_loops + 1)` at 3 (68 steps). Kits at the same: Boltz-2 `--recycling_steps 3`, Chai-1 `--num-trunk-recycles 4`,
RF3 `n_recycles=4`, OpenDDE `-c 4 -p 200 -e 1`, OpenFold3 through of3_fast.py. cf-af3 logged "(4 passes)" and
"200 steps x 1" for all seven. Trap: cf-af3's `--recycles` is passes after the first, but chai-1's is TOTAL passes, so a
default chai-1 run is 3 passes and one call (2.26 s warm on the A100) against the matched 3.25 s; ours_today.py now passes
chai-1 `--recycles=4 --chai-second-order`. Chai-1 matched, A100: 3.25 s warm, 4.28 s end to end (page: 3.26 / 4.26).

### Final GH200 numbers, 9 December 2026 (512 tokens, single sequence, 4 passes, 200 steps, 1 sample)
End to end, author's code / + kit / ColabFold (CUDA): RF3 37.4 / 20.8 / 1.48 s; OpenDDE (kit off) 33.9 / 22.2 / 3.71;
Mol-1 69.1 / - / 3.00; IntelliFold-2 94.7 / - / 4.66; OpenFold3 (cuEquivariance + DeepSpeed) 34.3 / 22.7 / 1.44;
Chai-1 (matched, 4 passes, two calls) ColabFold (CUDA) 1.75 s warm, 2.47 s end to end. ESMFold2.1 esm 3.5.1 fast 1.306 s,
+ bf16 DiT 1.295 s. OpenFold3 lengths (--cueq / --cueq --ds, peak GiB): 256 15.3 / 14.8 (4.4), 512 17.6 / 16.8 (13.2),
1,024 47.5 / 47.5 (18.6), 2,048 173.5 / 173.4 (69.2), 3,072 out of memory. A100 lengths --cueq --ds peaks: 4.4 / 13.2 /
18.5 GiB at 256 / 512 / 1,024; 2,048 out of memory.

### Chai-1's MSA padding
chai-lab pads every MSA to 16,384 rows (`MAX_MSA_DEPTH`) and its exported trunk runs the MSA module on all of them, in
fixed 4,096-row slices (any other depth fails inside trunk.pt). On the kit's eager transpile of trunk.pt with no other
lever (`c1pad2.sh`, depth set by `c1depth_sitecustomize.py`), A100 warm: 27.8 s at 16,384 rows, 23.5 s at the real rows
(-15%); CA deviation between the two (max 1.67 A) is the same as two runs at one depth (1.49 A). The kit's fast mode
already slices the rows (`msa_rows`); its `msa_pad` lever reported served=0 in exact and fast mode.

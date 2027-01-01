# if2_fast.py: if2_h2h.py with IntelliFold-2's documented kernels on (docs/kernels.md): LAYERNORM_TYPE=fast_layernorm, USE_DEEPSPEED_EVO_ATTENTION=true + CUTLASS v3.5.1
# if2_h2h.py: IntelliFold-2 (~/IntelliFold run_intellifold.py, --model v2), warm fold = T(seeds 42,43) - T(seed 42) in one
# process each; 4 passes (recycling_iters 3), 200 steps, 1 sample; GPU peak by nvidia-smi
import json, os, subprocess, sys, time, threading, pathlib, shutil
cases = json.load(open("cases.json")); only = sys.argv[1:] or list(cases)
H = os.path.expanduser("~")
def peak_watch(stop, out):
    while not stop.is_set():
        v = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, env={**os.environ, "LAYERNORM_TYPE": "fast_layernorm", "USE_DEEPSPEED_EVO_ATTENTION": "true", "CUTLASS_PATH": f"{H}/uplift/cutlass", "PATH": f"{H}/venv_intellifold/bin:" + os.environ["PATH"]}).stdout.strip()
        out.append(int(v.split()[0])); time.sleep(0.2)
e2e = os.environ.get("E2E") == "1"
res = {}
for name in only:
    seq, a3m = cases[name]; r = {}
    y = pathlib.Path(f"if2fast/{name}.yaml").absolute(); y.parent.mkdir(exist_ok=True)
    y.write_text(f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: {seq}\n      msa: {a3m or 'empty'}\n")
    for seeds in (("42",) if e2e else ("42,43",)):
        out = pathlib.Path(f"if2fast/out-{name}-{len(seeds)}").absolute()
        if out.exists(): shutil.rmtree(out)  # Stale files would turn a failed fold into a timing.
        stop = threading.Event(); mem = []; th = threading.Thread(target=peak_watch, args=(stop, mem)); th.start()
        t0 = time.time()
        p = subprocess.run([f"{H}/venv_intellifold/bin/python", f"{H}/h2h/if2_timed.py", str(y), "--cache", f"{H}/h2h/if2cache",
                            "--model", "v2", "--out_dir", str(out), "--seed", seeds, "--recycling_iters", "3",
                            "--sampling_steps", "200", "--num_diffusion_samples", "1", "--output_format", "pdb", "--override",
                            "--num_workers", "0"], cwd=f"{H}/IntelliFold", capture_output=True, text=True, env={**os.environ, "LAYERNORM_TYPE": "fast_layernorm", "USE_DEEPSPEED_EVO_ATTENTION": "true", "CUTLASS_PATH": f"{H}/uplift/cutlass", "PATH": f"{H}/venv_intellifold/bin:" + os.environ["PATH"]})
        t = time.time() - t0; stop.set(); th.join()
        import re
        ms = [float(x) for x in re.findall(r"H2H seed \d+ predict_and_save (\d+) ms", p.stdout + p.stderr)]
        # IntelliFold-2 can exit successfully after handling an error.
        if p.returncode:
            print(name, seeds, "FAILED: exit", p.returncode, (p.stdout + p.stderr)[-2500:], flush=True)
            break
        if not any(q.is_file() and q.stat().st_size for q in out.rglob("*") if q.suffix in (".pdb", ".cif")):
            print(name, seeds, "FAILED: no nonempty structure", (p.stdout + p.stderr)[-800:], flush=True)
            break
        if e2e:
            print("e2e", name, {"process_s": round(t, 1)}, flush=True)
            break
        if len(ms) < 2:
            print(name, seeds, "FAILED: missing seed timing", (p.stdout + p.stderr)[-2500:], flush=True)
            break
        res[name] = {"process_s": round(t, 1), "first_ms": round(ms[0]), "warm_ms": round(ms[1]), "gpu_peak_mib": max(mem)}
        open(f"if2fast/{name}.log","w").write(p.stdout + p.stderr); print("intellifold2 fast", name, res[name], flush=True)
# Only the two-seed run owns the warm record, including an empty failed run.
if not e2e:
    with open("if2_fast.json", "w") as f:
        json.dump(res, f, indent=1)

# mol1_fast.py <arm> <case>: mol1_h2h.py in Mol-1's OWN environment (~/uplift/mol1-venv: its requirements.txt - torch 2.12 cu130, cuEquivariance 0.10, opt_core f4f62fa - and pip install -e), fused LayerNorm (LAYERNORM_TYPE unset), CUDA 13 nvcc for its build; arms: default (cuequivariance/cuequivariance), fpf (flashpairformer/triattention, docs/kernels.md "faster"), fpf_tf32 (+ --enable_tf32 true). Was: Mol-1 (~/mol1/Mol-1 bfc01fa, mol-1-base.pt), seeds 101,102 - the second "Model forward time" is warm; 4 cycles, 200 steps, 1 sample, bf16, LAYERNORM_TYPE=torch
# "Model forward time" is the warm fold; 4 passes (N_cycle 4), 200 steps, 1 sample, bf16
import json, os, re, subprocess, sys, time, threading, pathlib, shutil
ARM = sys.argv[1]
ARGS = {"default": [], "fpf": ["--trimul_kernel", "flashpairformer", "--triatt_kernel", "triattention"], "fpf_tf32": ["--trimul_kernel", "flashpairformer", "--triatt_kernel", "triattention", "--enable_tf32", "true"]}[ARM]
cases = json.load(open("cases.json")); only = sys.argv[2:] or list(cases)
def peak_watch(stop, out):
    while not stop.is_set():
        v = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
        out.append(int(v.split()[0])); time.sleep(0.2)
H = os.path.expanduser("~"); res = {}
E2E = os.environ.get("E2E") == "1"  # e2e_all.sh: one fold per fresh process
for name in only:
    seq, a3m = cases[name]
    chain = {"sequence": seq, "count": 1}
    if a3m: chain["unpairedMsaPath"] = a3m; chain["pairedMsaPath"] = ""
    work = pathlib.Path("mol1") / ("one-fold" if E2E else "")
    work.mkdir(parents=True, exist_ok=True)
    jp = pathlib.Path(f"{work}/{name}.json").absolute()
    jp.write_text(json.dumps([{"name": name, "sequences": [{"proteinChain": chain}]}]))
    out = pathlib.Path(f"{work}/out-{ARM}-{name}").absolute()
    if out.exists(): shutil.rmtree(out)
    stop = threading.Event(); mem = []; th = threading.Thread(target=peak_watch, args=(stop, mem)); th.start()
    t0 = time.time()
    p = subprocess.run([f"{H}/uplift/mol1-venv/bin/python", "-c", "from mol.runner.batch_inference import mol_cli; mol_cli()", "pred",
                        "-i", str(jp), "-o", str(out), "--load_checkpoint_path", f"{H}/mol1_weights/mol-1-base.pt",
                        "--use_msa", "true" if a3m else "false", "-s", "101" if E2E else "101,102", "-c", "4",
                        "-p", "200", "-e", "1", "-d", "bf16", *ARGS],
                       cwd=f"{H}/mol1/Mol-1", capture_output=True, text=True, env={**{k: v for k, v in os.environ.items() if k != "LAYERNORM_TYPE"}, "PYTHONPATH": f"{H}/mol1/Mol-1", "MOL_ROOT_DIR": H, "CUDA_HOME": f"{H}/uplift/cuda13", "PATH": f"{H}/uplift/cuda13/bin:" + os.environ["PATH"]})
    t = time.time() - t0; stop.set(); th.join()
    open(f"{work}/{name}_{ARM}.log", "w").write(p.stdout + p.stderr)
    log = p.stdout + p.stderr
    fw = [float(x) for x in re.findall(r"Model forward time:\s*([\d.]+)", log)]
    if p.returncode or len(fw) < (1 if E2E else 2): print(name, "FAILED rc", p.returncode, log[-3000:]); continue
    if E2E:
        # The end-to-end measurement ends with a saved structure, as in if2_fast.py.
        if not any(q.is_file() and q.stat().st_size for q in out.rglob("*")
                   if q.name.lower().endswith((".cif", ".cif.gz", ".mmcif", ".mmcif.gz", ".pdb", ".pdb.gz"))):
            print(name, "FAILED: no nonempty structure", flush=True)
            continue
        print("e2e mol1", ARM, name, {"process_s": round(t, 1)}, flush=True)
        continue
    res[name] = {"process_s": round(t, 1), "first_ms": round(fw[0] * 1000), "warm_ms": round(fw[1] * 1000), "gpu_peak_mib": max(mem)}
    print("mol1", ARM, name, res[name], flush=True)
# Only the two-seed run owns the warm record, including an empty failed run.
if not E2E: json.dump(res, open(f"mol1_{ARM}.json", "w"), indent=1)

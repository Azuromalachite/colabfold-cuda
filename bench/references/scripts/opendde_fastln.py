# opendde_fastln.py: opendde_h2h.py with OpenDDE's documented LAYERNORM_TYPE=fast_layernorm (the baseline had it off)
# opendde_h2h.py: OpenDDE v1.1.0 (~/OpenDDE, ~/opendde_weights/opendde.pt), seeds 101,102 - the second "Model forward time" is warm; 4 cycles, 200 steps, 1 sample, bf16, cuEquivariance
# "Model forward time" is the warm fold; 4 passes (N_cycle 4), 200 steps, 1 sample, bf16
import json, os, re, subprocess, sys, time, threading, pathlib, shutil
cases = json.load(open("cases.json")); only = sys.argv[1:] or list(cases)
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
    jp = pathlib.Path(f"opendde/{name}.json").absolute(); jp.parent.mkdir(exist_ok=True)
    jp.write_text(json.dumps([{"name": name, "sequences": [{"proteinChain": chain}]}]))
    out = pathlib.Path(f"opendde/fln-out-{name}").absolute(); shutil.rmtree(out, ignore_errors=True)
    stop = threading.Event(); mem = []; th = threading.Thread(target=peak_watch, args=(stop, mem)); th.start()
    t0 = time.time()
    p = subprocess.run([f"{H}/venv_protenix/bin/python", "-c", "from runner.cli import opendde_cli; opendde_cli()", "pred",
                        "-i", str(jp), "-o", str(out), "--load_checkpoint_path", f"{H}/opendde_weights/opendde.pt", "--trimul_kernel", "cuequivariance", "--triatt_kernel", "cuequivariance",
                        "--use_msa", "true" if a3m else "false", "-s", "101" if E2E else "101,102", "-c", "4",
                        "-p", "200", "-e", "1", "-d", "bf16"],
                       cwd=f"{H}/OpenDDE-v1.1.0", capture_output=True, text=True, env={**os.environ, "PYTHONPATH": f"{H}/OpenDDE-v1.1.0:{H}/h2h/pydeps-ptx", "OPENDDE_ROOT_DIR": H, "LAYERNORM_TYPE": "fast_layernorm"})
    open(f"opendde/{name}_fastln.log", "w").write(p.stdout + p.stderr)
    t = time.time() - t0; stop.set(); th.join()
    log = p.stdout + p.stderr
    fw = [float(x) for x in re.findall(r"Model forward time:\s*([\d.]+)", log)]
    if p.returncode or len(fw) < (1 if E2E else 2): print(name, "FAILED rc", p.returncode, log[-3000:]); continue
    if E2E: print("e2e opendde ref", name, {"process_s": round(t, 1)}, flush=True); continue
    res[name] = {"process_s": round(t, 1), "first_ms": round(fw[0] * 1000), "warm_ms": round(fw[1] * 1000), "gpu_peak_mib": max(mem)}
    print("opendde ref", name, res[name], flush=True)
# Only the two-seed run owns the warm record, including an empty failed run.
if not E2E: json.dump(res, open("opendde_fastln.json", "w"), indent=1)

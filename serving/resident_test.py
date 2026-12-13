"""Both-resident router (stage 2: MolmoSpaces and RoboLab episodes at the same time), run from /opt/molmobot in the router image.
Starts RouterModel as the server does, then loads both engines at once for LOAD_SEC seconds: N_FLUX threads call FLUX with
changing instructions (each new one is encoded on the CPU) and N_MB threads run MolmoBot calls. Prints per-engine call times and
the summed GPU memory of both processes, sampled every 0.5 s: the peak must stay under the board's 24,192 MiB slice."""
import logging, os, subprocess, sys, threading, time
import numpy as np
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s", stream=sys.stdout)
import router_server as rs

N_FLUX, N_MB, LOAD_SEC = int(os.environ.get("N_FLUX", "6")), int(os.environ.get("N_MB", "2")), float(os.environ.get("LOAD_SEC", "90"))
def gpu_mib():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
    return sum(int(x) for x in out if x.isdigit())
t0 = time.time(); m = rs.RouterModel()
print(f"READY after {time.time() - t0:.0f}s flux_ready={m.flux_ready} mode={m.gate.mode} both_resident={rs.BOTH_RESIDENT} GPU {gpu_mib()} MiB", flush=True)
view = np.random.default_rng(0).integers(0, 255, (360, 640, 3), dtype=np.uint8)
q = np.array([0, -0.7, 0, -2.356, 0, 1.571, 0, 0.0], np.float32)
stop = threading.Event(); peak = [gpu_mib()]; lat = {"flux": [], "mb": []}; errs = []
def sampler():
    while not stop.is_set(): peak[0] = max(peak[0], gpu_mib()); time.sleep(0.5)
def flux_loop(k):
    c = rs.FluxClient(); i = 0
    while not stop.is_set():
        task = f"put the {['banana', 'mug', 'red block', 'bottle', 'spoon'][i % 5]} in bin number {k} of row {i // 5}"  # new text every 5th call
        t = time.perf_counter()
        try:
            chunk, ms = c.predict({"wrist": view, "left": view, "right": view}, q, task)
            assert np.isfinite(chunk).all(); lat["flux"].append(time.perf_counter() - t)
        except Exception as e: errs.append(f"flux {e!r}"[:300]); time.sleep(1)
        i += 1
def mb_loop(k):
    while not stop.is_set():
        t = time.perf_counter()
        try: m.mb._warm(); lat["mb"].append(time.perf_counter() - t)
        except Exception as e: errs.append(f"molmobot {e!r}"[:300]); time.sleep(1)
ths = [threading.Thread(target=sampler)] + [threading.Thread(target=flux_loop, args=(k,)) for k in range(N_FLUX)] + [threading.Thread(target=mb_loop, args=(k,)) for k in range(N_MB)]
for t in ths: t.start()
time.sleep(LOAD_SEC); stop.set()
for t in ths: t.join(60)
for k, v in lat.items():
    a = np.array(v) if v else np.array([np.nan])
    print(f"{k}: {len(v)} calls, median {np.median(a):.2f}s, p95 {np.percentile(a, 95):.2f}s, max {a.max():.2f}s", flush=True)
print(f"errors: {len(errs)} {errs[:3]}", flush=True)
print(f"GPU peak {peak[0]} MiB (limit 24192)", flush=True)
ok = m.flux_ready and not errs and peak[0] < 24192 and lat["flux"] and lat["mb"]
print("RESIDENT TEST", "PASS" if ok else "FAIL", flush=True)
m.close()

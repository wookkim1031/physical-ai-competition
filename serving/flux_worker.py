"""FLUX 3 Action worker for the router image.

Runs in the FLUX virtualenv (torch 2.10). Loads and warms the model exactly as flux_server.FluxModel does, then
answers the router (MolmoBot environment) over a Unix socket. One thread per connection; every GPU call still goes
through flux_server's single Batcher thread.

The router parks this engine while MolmoBot serves: the two do not fit the 24 GB slice together (FLUX peaks at 18 GB
with its text encoder on the GPU, MolmoBot needs 12.5 GB). flux_action forbids `policy.to()` after inference setup, so
parking swaps every parameter/buffer to a pinned CPU copy and back (the weights are frozen, so the copies stay valid):
park = drop the GPU tensors, unpark = one 0.3-1 s copy. While unparked the text encoder stays resident (no 8 GB
round trip per new prompt).

Wire (multiprocessing.connection; plain Python objects, bytes for arrays so the two numpy versions agree):
  {"op": "ping"}                         -> {"ok": True, "meta": {...}, "parked": bool}
  {"op": "park"} / {"op": "unpark"}      -> {"ok": True, "secs": float, "gpu_gb": float}
  {"op": "predict", "cams": {name: (bytes, shape)}, "state": [8 floats], "task": str}
                                         -> {"chunk": (bytes, shape), "ms": float} | {"error": str}
Env: FLUX_WORKER_SOCKET (default /tmp/flux_worker.sock), FLUX_START_PARKED=1 (park right after warm-up), and every
FLUX_* knob of flux_server.py.
"""
import gc
import logging
import os
import sys
import threading
import time
from multiprocessing.connection import Listener

import numpy as np
import torch

# Parking moves every weight to a new GPU address. CUDA graphs ("reduce-overhead") bake those addresses in, so the
# first call after an unpark re-records the graph, and cuBLAS cannot create its handle inside a capture
# (board run 391791206032d45b: CUBLAS_STATUS_NOT_INITIALIZED). FLUX_NO_CUDAGRAPHS=1 (default) compiles the same
# kernels without CUDA graphs, which also drops the graph pool from the GPU peak.
NO_CUDAGRAPHS = os.environ.get("FLUX_NO_CUDAGRAPHS", "1") == "1"
if NO_CUDAGRAPHS:
    _compile = torch.compile

    def _compile_without_graphs(*args, **kwargs):
        if kwargs.get("mode") == "reduce-overhead":
            kwargs["mode"] = "max-autotune-no-cudagraphs" if os.environ.get("FLUX_AUTOTUNE") == "1" else "default"
        return _compile(*args, **kwargs)

    torch.compile = _compile_without_graphs
    torch.compiler.cudagraph_mark_step_begin = lambda: None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flux_server as fs  # noqa: E402

log = logging.getLogger("flux_worker")
SOCK = os.environ.get("FLUX_WORKER_SOCKET", "/tmp/flux_worker.sock")
START_PARKED = os.environ.get("FLUX_START_PARKED", "1") == "1"
KEEP_CPU_COPY = os.environ.get("ROUTER_KEEP_CPU_COPY", "1") == "1"  # 0: free the pinned copy on unpark (small hosts)
# Stage 2 (2026-11-20): MolmoSpaces and RoboLab episodes arrive at the same time, so both engines stay on the GPU and nothing
# is parked. That fits the 24 GB slice only if FLUX's text encoder (8.9 GB) never visits the GPU: it stays on the CPU and
# encodes there (0.4-1.9 s per new instruction on 14 threads, measured on our workstation; contexts are cached per instruction).
BOTH_RESIDENT = os.environ.get("ROUTER_BOTH_RESIDENT", "1") == "1"
AUTHKEY = b"molmobot-flux-router"


class Parker:
    """GPU <-> pinned-CPU residency of frozen modules, at the tensor level (no module.to())."""

    def __init__(self, modules, keep_copy: bool = True):
        self.modules = list(modules)
        self.keep_copy = keep_copy
        self.pinned: dict[int, torch.Tensor] = {}
        self.on_gpu = True

    def _tensors(self):
        for m in self.modules:
            yield from m.parameters()
            yield from m.buffers()

    # flux_action builds its weights and caches in inference mode. Copies made outside it are normal tensors, and FLUX
    # then fails with "Inference tensors do not track version counter" (seen on the second unpark), so both directions
    # copy inside inference mode.
    @torch.inference_mode()
    def park(self) -> float:
        t0 = time.perf_counter()
        if self.on_gpu:
            for t in self._tensors():
                if t.device.type != "cuda":
                    continue
                key = id(t)
                if key not in self.pinned:
                    self.pinned[key] = t.data.to("cpu").pin_memory()
                t.data = self.pinned[key]
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self.on_gpu = False
        return time.perf_counter() - t0

    @torch.inference_mode()
    def unpark(self) -> float:
        t0 = time.perf_counter()
        if not self.on_gpu:
            for t in self._tensors():
                if t.device.type == "cuda":
                    continue
                key = id(t)
                t.data = self.pinned[key].to("cuda", non_blocking=True) if key in self.pinned else t.data.to("cuda")
            torch.cuda.synchronize()
            if not self.keep_copy:
                self.pinned.clear()
                gc.collect()
            self.on_gpu = True
        return time.perf_counter() - t0


class Engine:
    def __init__(self):
        self.model = fs.FluxModel()  # loads to GPU, warms every bucket (compiles when FLUX_COMPILE=1)
        pol = self.model.policy
        mods = [pol] if isinstance(pol, torch.nn.Module) else [m for m in vars(pol).values() if isinstance(m, torch.nn.Module)]
        frozen = getattr(pol, "frozen", None)
        self.encoder = getattr(frozen, "text_encoder", None) if frozen is not None else None
        vae = getattr(frozen, "video_vae", None) if frozen is not None else None
        if vae is not None and not isinstance(vae, torch.nn.Module):
            vae = getattr(vae, "module", None)  # flux_action wraps the VAE; the module inside holds the 2.3 GB
        if isinstance(vae, torch.nn.Module) and all(vae is not m for m in mods):
            mods.append(vae)
        if isinstance(self.encoder, torch.nn.Module) and all(self.encoder is not m for m in mods):
            mods.append(self.encoder)
        self.parker = Parker(mods, keep_copy=KEEP_CPU_COPY)
        self.policy = pol
        self.lock = threading.Lock()
        log.info("engine modules: %s", [type(m).__name__ for m in mods])
        if BOTH_RESIDENT and isinstance(self.encoder, torch.nn.Module):
            # offload flag off + encoder on the CPU: FluxActionPolicy._contexts then encodes where the encoder is
            self.encoder.to("cpu")
            pol._offload_text_encoder = False
            torch.set_num_threads(int(os.environ.get("FLUX_TEXT_THREADS", "8")))
            torch.cuda.empty_cache()
            # Hard budget beside MolmoBot's 12.0 GB (router_server.py). Set only now: the warm-up above encodes its caption
            # with the encoder on the GPU (18 GB for a moment), which is fine while MolmoBot is not loaded yet.
            torch.cuda.set_per_process_memory_fraction(
                min(1.0, float(os.environ.get("FLUX_MEM_GB", "10.5")) * 2**30 / torch.cuda.get_device_properties(0).total_memory))
            log.info("both-resident mode: text encoder stays on the %s, %d threads; reserved %.1f GB",
                     next(self.encoder.parameters()).device, torch.get_num_threads(), _gpu_gb())

    @property
    def parked(self) -> bool:
        return not self.parker.on_gpu

    def park(self) -> float:
        if BOTH_RESIDENT:
            return 0.0
        with self.lock:
            if hasattr(self.policy, "_offload_text_encoder"):
                self.policy._offload_text_encoder = True  # a stray call while parked must not assume a resident encoder
            return self.parker.park()

    def unpark(self) -> float:
        if BOTH_RESIDENT:
            return 0.0
        with self.lock:
            secs = self.parker.unpark()
            if hasattr(self.policy, "_offload_text_encoder"):
                self.policy._offload_text_encoder = False  # encoder resident while FLUX owns the GPU
            self.model.batcher.device = torch.device("cuda")
            return secs

    def predict(self, cams, state, task) -> np.ndarray:
        if self.parked:
            raise RuntimeError("FLUX engine is parked on the CPU")
        return self.model.batcher.submit(cams, state, task).result(timeout=fs.INFER_TIMEOUT)


def _arr(packed, dtype):
    data, shape = packed
    return np.frombuffer(data, dtype=dtype).reshape(shape)


def _gpu_gb() -> float:
    return torch.cuda.memory_reserved() / 2**30


def _serve(conn, engine: Engine, peer_id: int) -> None:
    calls = 0
    try:
        while True:
            msg = conn.recv()
            op = msg.get("op") if isinstance(msg, dict) else None
            if op == "ping":
                conn.send({"ok": True, "meta": engine.model.metadata, "parked": engine.parked})
            elif op == "park":
                secs = engine.park()
                log.info("parked in %.1fs (reserved %.1f GB)", secs, _gpu_gb())
                conn.send({"ok": True, "secs": secs, "gpu_gb": _gpu_gb()})
            elif op == "unpark":
                secs = engine.unpark()
                log.info("unparked in %.1fs (reserved %.1f GB)", secs, _gpu_gb())
                conn.send({"ok": True, "secs": secs, "gpu_gb": _gpu_gb()})
            elif op == "predict":
                t0 = time.perf_counter()
                try:
                    cams = {k: _arr(v, np.uint8) for k, v in msg["cams"].items()}
                    state = np.asarray(msg["state"], dtype=np.float32).reshape(8)
                    chunk = np.ascontiguousarray(engine.predict(cams, state, str(msg["task"])), dtype=np.float32)
                    conn.send({"chunk": (chunk.tobytes(), chunk.shape), "ms": (time.perf_counter() - t0) * 1e3})
                    calls += 1
                except Exception as error:  # noqa: BLE001
                    log.exception("predict failed (conn %d)", peer_id)
                    conn.send({"error": repr(error)})
            else:
                break
    except (EOFError, ConnectionResetError, BrokenPipeError):
        pass
    finally:
        conn.close()
        if calls:
            log.info("conn %d closed after %d calls", peer_id, calls)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s", stream=sys.stdout)
    engine = Engine()
    if START_PARKED and not BOTH_RESIDENT:
        log.info("parked after warm-up in %.1fs (reserved %.1f GB)", engine.park(), _gpu_gb())
    if os.path.exists(SOCK):
        os.unlink(SOCK)
    n = 0
    with Listener(SOCK, "AF_UNIX", authkey=AUTHKEY) as listener:
        os.chmod(SOCK, 0o600)
        log.info("flux worker ready on %s (parked=%s)", SOCK, engine.parked)
        while True:
            conn = listener.accept()
            n += 1
            threading.Thread(target=_serve, args=(conn, engine, n), name=f"flux-conn-{n}", daemon=True).start()


if __name__ == "__main__":
    main()

"""Router image (v5): MolmoBot-DROID for MolmoSpaces, FLUX 3 Action for RoboLab and the real robot.

One positronic session protocol on port 8000, one client stack (the v3-f1-flow2 RTC stack plus the second shoulder
camera). Each session picks its engine on its first observation:
  * images 624x352 (MolmoSpaces)            -> MolmoBot path, byte-for-byte the v3 server (molmobot_server.py beside this file);
  * images 1280x720 (RoboLab, real Franka)  -> FLUX 3 Action, served by flux_worker.py in its own interpreter over a Unix socket.
ROUTER_FORCE=molmobot|flux overrides the choice (local tests).

GPU residency. The two engines do not fit the 24 GB slice together (MolmoBot 12.5 GB, FLUX up to 18 GB), so only
the engine in use is on the GPU; the other waits in pinned CPU memory (150 GiB available). A session whose engine
is parked switches the gate: the other engine is parked (after its sessions have closed, up to ROUTER_MIXED_WAIT_SEC)
and this one is brought back (MolmoBot 0.3 s, FLUX about 1 s). A run uses one simulator, so this happens once.

FLUX under the RTC stack. The client calls every CALL_AFTER seconds with the remaining plan and switches to a new chunk
at the action due at arrival (positronic RTCSchedule). FLUX predicts 32 actions (2.1 s) and is slow when 12 sessions
share the slice, so a chunk aligned to its observation time would be stale on arrival. The FLUX path therefore
  * returns the client's remaining plan unchanged while it still holds more than ROUTER_FLUX_REPLAN_ROWS rows (no GPU);
  * otherwise runs FLUX and returns  plan + hold rows up to the expected arrival time + the FLUX chunk,
    so the fresh chunk starts when it arrives and the arm is (nearly) at the state FLUX observed.
Env: ROUTER_FORCE, ROUTER_DEFAULT_ENGINE=molmobot, ROUTER_FLUX_REPLAN_ROWS=8, ROUTER_PAD_FACTOR=1.15,
     ROUTER_PAD_MARGIN=0.3, ROUTER_MIXED_WAIT_SEC=10, ROUTER_REQUIRE_FLUX=1, ROUTER_FLUX_WAIT_SEC=1500,
     FLUX_PYTHON, FLUX_WORKER_SOCKET=/tmp/flux_worker.sock, FLUX_SWAP_EXT=0; everything else as molmobot_server.py.
"""
import gc
import logging
import math
import os
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Client
from typing import Any

import numpy as np
import torch
from positronic_model_server.server import Model, Session
from positronic_model_server.server_wire import ServedHostPort
from positronic_model_server.spec import component, parallel, sequence
from positronic_model_server.websocket_wire import WebsocketWire

# Both engines on one 24,192 MiB slice (2026-11-20 test on an H100 without a limit: 24,452 MiB with MolmoBot batches of 4).
# Each process gets a hard PyTorch budget so neither can starve the other, and MolmoBot batches at most 2 (the board averaged
# 1.19 per batch): MolmoBot 12.0 GB + FLUX 10.5 GB + two CUDA contexts (~0.9 GB) stay under the slice.
if os.environ.get("ROUTER_BOTH_RESIDENT", "1") == "1":
    os.environ["MOLMOBOT_MAX_BATCH"] = os.environ.get("ROUTER_MB_MAX_BATCH", "2")
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, float(os.environ.get("ROUTER_MB_MEM_GB", "12.0")) * 2**30 / torch.cuda.get_device_properties(0).total_memory))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import molmobot_server as mb  # noqa: E402  (the v3 server: model, batcher, session, constants)

log = logging.getLogger("router")

EXT1, EXT2, WRIST = mb.EXTERIOR, "image.exterior_2", mb.WRIST
FORCE = os.environ.get("ROUTER_FORCE", "").strip().lower()
DEFAULT_ENGINE = os.environ.get("ROUTER_DEFAULT_ENGINE", "molmobot").strip().lower()
FLUX_REPLAN_ROWS = int(os.environ.get("ROUTER_FLUX_REPLAN_ROWS", "8"))
# v10 (13 Dec): 1.05 / 0.10 instead of 1.15 / 0.3. On the board the answer reaches the client 15-40 ms (p99 80 ms) after
# this call returns, so the old padding kept the arm still 3-4 rows (0.2-0.27 s) longer than needed on every FLUX call
# (about 10 % of the episode clock). ROUTER_PAD_FACTOR=1.15 ROUTER_PAD_MARGIN=0.3 restores the v7 timing exactly.
PAD_FACTOR = float(os.environ.get("ROUTER_PAD_FACTOR", "1.05"))
PAD_MARGIN = float(os.environ.get("ROUTER_PAD_MARGIN", "0.10"))
MIXED_WAIT_SEC = float(os.environ.get("ROUTER_MIXED_WAIT_SEC", "10"))
KEEP_CPU_COPY = os.environ.get("ROUTER_KEEP_CPU_COPY", "1") == "1"  # 0: free the pinned copy on unpark (small hosts)
PARK_AFTER_WARMUP = os.environ.get("ROUTER_PARK_AFTER_WARMUP", "1") == "1"  # 0 only on a GPU that fits both engines
# Stage 2 sends MolmoSpaces and RoboLab episodes at the same time (rules, read 2026-11-20): both engines stay on the GPU
# (MolmoBot ~11 GB + FLUX ~10 GB with its text encoder on the CPU, see flux_worker.py) and the gate never switches.
BOTH_RESIDENT = os.environ.get("ROUTER_BOTH_RESIDENT", "1") == "1"
SKIP_MOLMOBOT = os.environ.get("ROUTER_SKIP_MOLMOBOT", "0") == "1"  # test only: FLUX path on a host too small for both
REQUIRE_FLUX = os.environ.get("ROUTER_REQUIRE_FLUX", "1") == "1"
FLUX_WAIT_SEC = float(os.environ.get("ROUTER_FLUX_WAIT_SEC", "1500"))
FLUX_PYTHON = os.environ.get("FLUX_PYTHON", "/home/johan/flux-test/src/.venv/bin/python")
FLUX_WORKER = os.environ.get("FLUX_WORKER", "/opt/flux/flux_worker.py")
FLUX_SOCK = os.environ.get("FLUX_WORKER_SOCKET", "/tmp/flux_worker.sock")
FLUX_AUTHKEY = b"molmobot-flux-router"
FLUX_SWAP_EXT = os.environ.get("FLUX_SWAP_EXT", "0") == "1"
FLUX_MAX_JOINT_DELTA = float(os.environ.get("FLUX_MAX_JOINT_DELTA", str(mb.MAX_JOINT_DELTA)))
# v10: 12 s (was 30 s, above the board's 15 s limit per call). A call that times out or fails on the worker no longer
# raises / marks FLUX dead for the whole run: the session holds its pose and asks again, and only after
# ROUTER_FLUX_MAX_FAILS failures in a row (or a dead worker) falls back to MolmoBot as before.
FLUX_TIMEOUT = float(os.environ.get("ROUTER_FLUX_TIMEOUT", "12"))
FLUX_MAX_FAILS = int(os.environ.get("ROUTER_FLUX_MAX_FAILS", "3"))
# Gripper hysteresis for FLUX chunks (27 Nov): close only above GRIP_CLOSE, open only below GRIP_OPEN, and keep a new
# state at least GRIP_DWELL rows. Defaults (0.5 / 0.5 / 0) are the v7-router behaviour.
FLUX_GRIP_CLOSE = float(os.environ.get("ROUTER_FLUX_GRIP_CLOSE", "0.5"))
FLUX_GRIP_OPEN = float(os.environ.get("ROUTER_FLUX_GRIP_OPEN", "0.5"))
FLUX_GRIP_DWELL = int(os.environ.get("ROUTER_FLUX_GRIP_DWELL", "0"))
ENGINES = ("molmobot", "flux")


def client_stack(fps: float, execute: int, rtc: bool) -> dict[str, Any]:
    """molmobot_server.client_stack with the second shoulder camera selected and bounded like the first."""
    fields = [EXT1, EXT2, WRIST, mb.JOINTS, mb.GRIP, mb.TASK] + ([mb.EST_LATENCY, mb.MEAS_LATENCY] if rtc else [])
    obs = sequence(
        component("select_observation_fields", mapping={k: k for k in fields}),
        component("transform_images", width=mb.IMAGE_BOUND, height=mb.IMAGE_BOUND, mode="bound",
                  paths=[[EXT1], [EXT2], [WRIST]]),
    )
    if rtc:
        action = component("joint_position_action", joints_key=mb.OUT_JOINTS, grip_key=mb.OUT_GRIP, num_joints=7,
                           commands_path=[mb.PREFIX, mb.PREFIX_ACTIONS])
        schedule = component("rtc_schedule", fps=fps, call_after_sec=mb.CALL_AFTER,
                             latency_estimate={"statistic": "max", "last": 5, "max_sec": mb.MAX_DELAY})
    else:
        action = component("absolute_joints_action", tgt_joints_key="robot_command.joints", tgt_grip_key="target_grip",
                           num_joints=7)
        schedule = component("chunked_schedule", fps=fps, horizon_sec=execute / fps)
    act = sequence(component("set_control_mode", mode=mb.DROID_IMPEDANCE), action)
    return sequence(schedule, parallel(obs, act), component("encode_images", quality=90))


# ---- GPU residency -----------------------------------------------------------------------------------------------
class Parker:
    """GPU <-> pinned-CPU residency of frozen modules, at the tensor level. The weights never change, so the pinned
    copies stay valid: a park drops the GPU tensors, an unpark copies back (0.3 s for MolmoBot's 10 GB)."""

    def __init__(self, modules, keep_copy: bool = True):
        self.modules = list(modules)
        self.keep_copy = keep_copy
        self.pinned: dict[int, torch.Tensor] = {}
        self.on_gpu = True

    def _tensors(self):
        for m in self.modules:
            yield from m.parameters()
            yield from m.buffers()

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


class FluxClient:
    """One connection to the FLUX worker; calls are serialized per connection."""

    def __init__(self):
        self._conn = Client(FLUX_SOCK, "AF_UNIX", authkey=FLUX_AUTHKEY)
        self._lock = threading.Lock()

    def _call(self, msg: dict[str, Any], timeout: float) -> dict[str, Any]:
        with self._lock:
            self._conn.send(msg)
            if not self._conn.poll(timeout):
                raise TimeoutError(f"FLUX worker answered nothing within {timeout:.0f}s ({msg.get('op')})")
            reply = self._conn.recv()
        if "error" in reply:
            raise RuntimeError(f"FLUX worker: {reply['error']}")
        return reply

    def ping(self) -> dict[str, Any]:
        return self._call({"op": "ping"}, 30)

    def park(self) -> dict[str, Any]:
        return self._call({"op": "park"}, 120)

    def unpark(self) -> dict[str, Any]:
        return self._call({"op": "unpark"}, 120)

    def predict(self, cams: dict[str, np.ndarray], state: np.ndarray, task: str) -> tuple[np.ndarray, float]:
        packed = {k: (np.ascontiguousarray(v, dtype=np.uint8).tobytes(), tuple(v.shape)) for k, v in cams.items()}
        reply = self._call({"op": "predict", "cams": packed, "state": [float(x) for x in state], "task": task},
                           FLUX_TIMEOUT)
        data, shape = reply["chunk"]
        return np.frombuffer(data, dtype=np.float32).reshape(shape).copy(), float(reply["ms"])

    def close(self) -> None:
        try:
            with self._lock:
                self._conn.send({"op": "close"})
        except Exception:  # noqa: BLE001
            pass
        self._conn.close()


class Gate:
    """Which engine owns the GPU, and how many sessions use each engine."""

    def __init__(self, model: "RouterModel"):
        self.model = model
        self.cond = threading.Condition()
        self.mode: str | None = None
        self.active = {e: 0 for e in ENGINES}
        self.switches = 0

    def acquire(self, engine: str) -> None:
        other = "flux" if engine == "molmobot" else "molmobot"
        with self.cond:
            if BOTH_RESIDENT:
                self.active[engine] += 1
                return
            if self.mode != engine:
                if self.active[other]:
                    log.warning("session needs %s while %d %s sessions are active; waiting up to %.0fs", engine,
                                self.active[other], other, MIXED_WAIT_SEC)
                    self.cond.wait_for(lambda: self.active[other] == 0, timeout=MIXED_WAIT_SEC)
                    if self.active[other]:
                        log.error("switching to %s with %d %s sessions still active (both simulators at once?)", engine,
                                  self.active[other], other)
                self.switch(engine)
            self.active[engine] += 1

    def release(self, engine: str) -> None:
        with self.cond:
            self.active[engine] = max(0, self.active[engine] - 1)
            self.cond.notify_all()

    def switch(self, engine: str) -> None:
        """Park the other engine, bring `engine` to the GPU. Called with the condition held, or at start-up."""
        if BOTH_RESIDENT:
            return
        t0 = time.perf_counter()
        info: dict[str, Any] = {}
        if engine == "flux":
            if self.model.mb_parker is not None:
                self.model.mb_parker.park()
            try:
                info = self.model.flux_ctl.unpark()
            except Exception:
                if self.model.mb_parker is not None:
                    self.model.mb_parker.unpark()  # leave the GPU to MolmoBot again before giving up on FLUX
                raise
        else:
            if self.model.flux_alive():
                try:
                    info = self.model.flux_ctl.park()
                except Exception as error:  # noqa: BLE001
                    log.error("could not park FLUX (%r); continuing with MolmoBot", error)
                    self.model.mark_flux_dead()
            self.model.mb_parker.unpark()
        self.mode = engine
        self.switches += 1
        log.info("GPU now serves %s (switch %d took %.1fs; flux worker: %.1fs, %.1f GB reserved there; here %.1f GB)",
                 engine, self.switches, time.perf_counter() - t0, info.get("secs", 0.0), info.get("gpu_gb", 0.0),
                 torch.cuda.memory_reserved() / 2**30)


# ---- sessions ----------------------------------------------------------------------------------------------------
class RouterSession(Session):
    def __init__(self, model: "RouterModel", stack, metadata, fps: float, execute: int, rtc: bool):
        super().__init__(stack, metadata=metadata)
        self.model = model
        self.fps, self.execute, self.rtc = fps, execute, rtc
        self.engine: str | None = None
        self.mb_session: mb.MolmoBotSession | None = None
        self.flux: FluxClient | None = None
        self.calls = self.flux_calls = 0
        self._flux_fails = 0  # failed FLUX calls in a row
        self._last_grip_cmd: float | None = None  # gripper command of the last row sent to the client

    def _choose(self, obs) -> str:
        if FORCE in ENGINES:
            choice, why = FORCE, "ROUTER_FORCE"
        else:
            img = np.asarray(obs[EXT1])
            h, w = int(img.shape[0]), int(img.shape[1])
            # MolmoSpaces renders 624x352. RoboLab and the real robot send 1280x720, which the client's transform
            # bounds to 640x360 before it reaches us. Anything larger than MolmoSpaces' frame goes to FLUX.
            choice = "flux" if (w > 630 or h > 355) else "molmobot"
            why = f"image {w}x{h}"
        if choice == "flux" and not self.model.flux_ready:
            log.error("FLUX engine wanted (%s) but the worker is not available; falling back to MolmoBot", why)
            choice = "molmobot"
        try:
            self.model.gate.acquire(choice)
        except Exception as error:  # noqa: BLE001
            if choice != "flux" or self.model.mb is None:
                raise
            log.error("switch to FLUX failed (%r); this session and later ones use MolmoBot", error)
            self.model.mark_flux_dead()
            choice, why = "molmobot", why + ", FLUX failed"
            self.model.gate.acquire(choice)
        log.info("session engine=%s (%s)", choice, why)
        try:  # v10 diagnostics: what this simulator sends (tells RoboLab from MolmoSpaces lab in the board log)
            shapes = {k: tuple(np.asarray(v).shape) for k, v in obs.items() if k.startswith("image.") and v is not None}
            log.info("session obs: images=%s grip=%.3f task=%r", shapes,
                     float(np.asarray(obs[mb.GRIP], dtype=np.float32).reshape(-1)[0]), str(obs.get(mb.TASK, ""))[:160])
        except Exception as error:  # noqa: BLE001  (a log line must never cost an episode)
            log.warning("session obs summary failed: %r", error)
        if choice == "molmobot":
            self.mb_session = mb.MolmoBotSession(self.model.mb.agent, self.model.mb.batcher, self.client_stack, {},
                                                 self.fps, self.rtc)
        else:
            self.flux = FluxClient()
        return choice

    def infer(self, obs: dict[str, Any]):
        if self.engine is None:
            self.engine = self._choose(obs)
        self.calls += 1
        if self.engine == "molmobot":
            return self.mb_session.infer(obs)
        try:
            return self._infer_flux(obs)
        except (EOFError, BrokenPipeError, ConnectionError, OSError) as error:
            if self.model.mb is None:
                raise
            log.error("FLUX worker lost mid-episode (%r); switching this session to MolmoBot", error)
            self.model.mark_flux_dead()
            self.model.gate.release("flux")
            self.flux = None
            self.engine = None
            return self.infer(obs)  # re-chooses: FLUX is marked dead, so MolmoBot takes over

    def close(self) -> None:
        if self.flux is not None:
            self.flux.close()
        if self.mb_session is not None:
            self.mb_session.close()
        if self.engine is not None:
            self.model.gate.release(self.engine)

    # ---- FLUX path -----------------------------------------------------------------------------------------------
    @staticmethod
    def _frame(obs, key):
        img = np.asarray(obs[key])
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"{key}: expected HWC RGB, got {img.shape}")
        return img if img.dtype == np.uint8 else np.clip(img, 0, 255).astype(np.uint8)

    def _plan_rows(self, obs) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
        """The client's remaining plan as output rows, aligned so row 0 is the action running at the observation."""
        info: dict[str, Any] = {"meas": mb._finite(obs.get(mb.MEAS_LATENCY))}
        plan = obs.get(mb.PREFIX) or {}
        rows = plan.get(mb.PREFIX_ACTIONS) or []
        obs_offset = mb._finite(plan.get(mb.OBS_OFFSET)) or 0.0
        skipped = max(0, math.floor(round(-obs_offset * 1e9) * self.fps / 1e9))
        rows = rows[skipped:]
        out = []
        for r in rows:
            joints = np.asarray(r[mb.OUT_JOINTS], dtype=np.float32).reshape(7)
            grip = np.asarray(r[mb.OUT_GRIP], dtype=np.float32).reshape(1)
            out.append({mb.OUT_JOINTS: joints, mb.OUT_GRIP: grip})
        info.update(plan=len(rows), skipped=skipped)
        return out, info

    def _rows_from_chunk(self, chunk: np.ndarray, ref: np.ndarray, prev_grip: float) -> list[dict[str, np.ndarray]]:
        out = []
        closed = prev_grip > 0.5
        since = getattr(self, "_grip_since", 10**6)  # rows since the last gripper switch (session state)
        for a in chunk:
            joints = a[:7].astype(np.float32).copy()
            delta = joints - ref
            scale = float(np.max(np.abs(delta))) / FLUX_MAX_JOINT_DELTA
            if scale > 1.0:
                joints = ref + delta / scale
            ref = joints
            if since >= FLUX_GRIP_DWELL:
                if not closed and a[7] > FLUX_GRIP_CLOSE:
                    closed, since = True, 0
                elif closed and a[7] < FLUX_GRIP_OPEN:
                    closed, since = False, 0
            since += 1
            out.append({mb.OUT_JOINTS: joints.astype(np.float32), mb.OUT_GRIP: np.array([1.0 if closed else 0.0], dtype=np.float32)})
        self._grip_since = since
        return out

    def _infer_flux(self, obs: dict[str, Any]):
        t0 = time.perf_counter()
        q = np.asarray(obs[mb.JOINTS], dtype=np.float32).reshape(7)
        grip = float(np.asarray(obs[mb.GRIP], dtype=np.float32).reshape(-1)[0])
        task = str(obs.get(mb.TASK, "") or "")
        plan, info = self._plan_rows(obs) if self.rtc else ([], {"meas": None, "plan": 0})
        first_call = self.rtc and not plan and info["meas"] is None
        if self.rtc and len(plan) > FLUX_REPLAN_ROWS:
            return plan  # enough plan left: a fresh chunk now would be stale on arrival; no GPU work

        ext_a = EXT1 if EXT1 in obs else EXT2
        ext_b = EXT2 if EXT2 in obs else ext_a
        left, right = (ext_b, ext_a) if FLUX_SWAP_EXT else (ext_a, ext_b)
        cams = {"wrist": self._frame(obs, WRIST), "left": self._frame(obs, left), "right": self._frame(obs, right)}
        state = np.concatenate([q, [grip]]).astype(np.float32)
        try:
            chunk, worker_ms = self.flux.predict(cams, state, task)  # (32, 8): joints in rad + gripper closed fraction
        except (TimeoutError, RuntimeError) as error:  # slow or failed call on a living worker: hold, ask again
            return self._flux_failed(error, plan, q, grip)
        self._flux_fails = 0
        self.flux_calls += 1

        if not self.rtc:
            rows = self._rows_from_chunk(chunk, q, grip)
            return [{mb.ACTION: np.concatenate([r[mb.OUT_JOINTS], r[mb.OUT_GRIP]]).astype(np.float32)} for r in rows]
        if first_call:
            out = self._rows_from_chunk(chunk, q, grip)  # the client plays the first chunk from its arrival: no padding
            self._log(info, worker_ms, t0, pad=0, kept=0, out=len(out), first=True)
            return self._sent(out)

        latency = time.perf_counter() - t0  # this call's own duration: queueing on the worker included
        n_pad = int(math.ceil((PAD_FACTOR * latency + PAD_MARGIN) * self.fps))
        n_rem = len(plan)
        if n_pad <= n_rem:
            kept = plan[:n_pad]  # fast server: the plan covers the latency; splice the chunk in at its own row
            ref = kept[-1][mb.OUT_JOINTS] if kept else q
            g0 = float(kept[-1][mb.OUT_GRIP][0]) if kept else grip
            out = kept + self._rows_from_chunk(chunk[n_pad:], ref, g0)
        else:
            # slow server: finish the plan, hold until the answer can have arrived, then play the chunk minus the
            # rows the plan already covered
            hold = plan[-1] if plan else self._hold_row(q, grip)
            out = plan + [hold] * (n_pad - n_rem) + self._rows_from_chunk(chunk[n_rem:], hold[mb.OUT_JOINTS],
                                                                             float(hold[mb.OUT_GRIP][0]))
        self._log(info, worker_ms, t0, pad=n_pad, kept=n_rem, out=len(out), first=False)
        return self._sent(out)

    def _sent(self, rows):
        if rows:
            self._last_grip_cmd = float(rows[-1][mb.OUT_GRIP][0])
        return rows

    def _hold_row(self, q: np.ndarray, grip: float) -> dict[str, np.ndarray]:
        """Stay at the measured joints with the gripper as last commanded. The measured opening is only a fallback: a
        gripper closed on a thick object reads under 0.5, and a hold row built from it would let the object go."""
        cmd = self._last_grip_cmd if self._last_grip_cmd is not None else (1.0 if grip > 0.5 else 0.0)
        return {mb.OUT_JOINTS: q.copy(), mb.OUT_GRIP: np.array([cmd], dtype=np.float32)}

    def _flux_failed(self, error: Exception, plan, q: np.ndarray, grip: float):
        self._flux_fails += 1
        log.error("FLUX call failed (%r), %d in a row", error, self._flux_fails)
        if self._flux_fails >= FLUX_MAX_FAILS or not self.model.flux_alive():
            raise ConnectionError(f"FLUX failed {self._flux_fails} calls in a row: {error!r}")  # infer(): MolmoBot takes over
        if isinstance(error, TimeoutError):  # the late answer would be read as the next call's: use a new connection
            try:
                self.flux.close()
            except Exception:  # noqa: BLE001
                pass
            self.flux = FluxClient()
        hold = plan[-1] if plan else self._hold_row(q, grip)
        if not self.rtc:
            return [{mb.ACTION: np.concatenate([hold[mb.OUT_JOINTS], hold[mb.OUT_GRIP]]).astype(np.float32)}]
        # the rest of the plan, then stay there; at most FLUX_REPLAN_ROWS rows, so the next call asks FLUX again
        return self._sent(plan + [hold] * max(1, FLUX_REPLAN_ROWS - len(plan)))

    def _log(self, info, worker_ms, t0, *, pad, kept, out, first):
        if mb.LOG_EVERY and self.flux_calls % mb.LOG_EVERY == 0:
            meas = info.get("meas")
            log.info("flux call %d (session call %d) meas=%s plan=%d pad=%d kept=%d out=%d first=%s worker=%.0fms total=%.0fms",
                     self.flux_calls, self.calls, "-" if meas is None else f"{meas:.3f}", info.get("plan", 0), pad, kept,
                     out, first, worker_ms, (time.perf_counter() - t0) * 1e3)


# ---- model -------------------------------------------------------------------------------------------------------
class RouterModel(Model):
    def __init__(self):
        super().__init__(parameters={"fps": mb.FPS, "execute": mb.EXECUTE, "rtc": mb.RTC},
                         metadata={"router": "v5", "force": FORCE or None, "default_engine": DEFAULT_ENGINE,
                                   "flux_replan_rows": FLUX_REPLAN_ROWS, "pad_factor": PAD_FACTOR,
                                   "pad_margin": PAD_MARGIN})
        # Order matters for the 24 GB slice: the worker loads, warms and parks FLUX while the GPU is empty; the
        # warm-up through the socket (FLUX unparked, 17.5 GB) also happens before MolmoBot takes its 12.5 GB.
        self.flux_ready = False
        self.flux_ctl: FluxClient | None = None
        self.worker = self._start_worker()
        self._wait_for_flux()
        self.mb = None
        self.mb_parker = None
        if SKIP_MOLMOBOT:
            if not self.flux_ready:
                raise RuntimeError("ROUTER_SKIP_MOLMOBOT=1 needs a working FLUX worker")
            self.gate = Gate(self)
            self.gate.mode = "flux"
            log.warning("ROUTER_SKIP_MOLMOBOT=1: test mode, FLUX only")
            log.info("ROUTER READY: mode=flux flux_ready=True (MolmoBot skipped)")
            return
        self.mb = mb.MolmoBotModel()  # loads + warms MolmoBot exactly as the v3 image
        self.metadata.update({f"molmobot.{k}": v for k, v in self.mb.metadata.items()})
        mods = [m for m in vars(self.mb.agent).values() if isinstance(m, torch.nn.Module)]
        self.mb_parker = Parker(mods, keep_copy=KEEP_CPU_COPY)
        if KEEP_CPU_COPY and self.flux_ready and not BOTH_RESIDENT:
            # Build the pinned CPU copy now (about 8 s), so the first switch to FLUX in a run costs 0.3 s, not 8 s
            # inside a session's first call (15 s limit).
            t_park, t_unpark = self.mb_parker.park(), self.mb_parker.unpark()
            log.info("MolmoBot pinned copy ready (park %.1fs, unpark %.1fs)", t_park, t_unpark)
        self.gate = Gate(self)
        self.gate.mode = "both" if BOTH_RESIDENT and self.flux_ready else "molmobot"
        if self.flux_ready and DEFAULT_ENGINE == "flux":
            self.gate.switch("flux")
        log.info("ROUTER READY: mode=%s flux_ready=%s reserved here %.1f GB", self.gate.mode, self.flux_ready,
                 torch.cuda.memory_reserved() / 2**30)

    def flux_alive(self) -> bool:
        return self.flux_ready and self.worker is not None and self.worker.poll() is None

    def mark_flux_dead(self) -> None:
        if self.flux_ready:
            code = None if self.worker is None else self.worker.poll()
            log.error("FLUX marked unavailable (worker exit code %s); MolmoBot serves every new session", code)
        self.flux_ready = False

    def _start_worker(self):
        if not os.path.exists(FLUX_PYTHON) or not os.path.exists(FLUX_WORKER):
            log.error("FLUX worker not installed (%s / %s)", FLUX_PYTHON, FLUX_WORKER)
            return None
        env = dict(os.environ)
        env.setdefault("FLUX_WORKER_SOCKET", FLUX_SOCK)
        log.info("starting the FLUX worker: %s %s", FLUX_PYTHON, FLUX_WORKER)
        return subprocess.Popen([FLUX_PYTHON, FLUX_WORKER], cwd=os.path.dirname(FLUX_WORKER), env=env)

    def _wait_for_flux(self) -> None:
        t0 = time.perf_counter()
        last_log = 0.0
        predict_failures = 0
        while self.worker is not None and time.perf_counter() - t0 < FLUX_WAIT_SEC and predict_failures < 3:
            if self.worker.poll() is not None:
                log.error("FLUX worker exited with code %s during start-up", self.worker.returncode)
                break
            if os.path.exists(FLUX_SOCK):
                try:
                    ctl = FluxClient()
                    meta = ctl.ping().get("meta", {})
                    ctl.unpark()
                    view = np.zeros((360, 640, 3), dtype=np.uint8)
                    q = np.array([0, -0.7, 0, -2.356, 0, 1.571, 0, 0.0], np.float32)
                    for i in range(2):
                        chunk, ms = ctl.predict({"wrist": view, "left": view, "right": view}, q, "pick up the cup")
                        log.info("FLUX warm-up through the worker %d: %.0f ms, chunk %s", i, ms, chunk.shape)
                    if PARK_AFTER_WARMUP:
                        ctl.park()
                    self.flux_ctl = ctl
                    self.flux_ready = True
                    self.metadata.update({f"flux.{k}": v for k, v in meta.items()})
                    log.info("FLUX worker ready after %.0fs: %s", time.perf_counter() - t0, meta)
                    return
                except Exception as error:  # noqa: BLE001
                    log.warning("FLUX worker not ready yet: %r", error)
                    if "FLUX worker:" in str(error):  # the worker answered with an error: a broken engine, not a slow one
                        predict_failures += 1
            if time.perf_counter() - last_log > 30:
                log.info("waiting for the FLUX worker on %s (%.0fs)", FLUX_SOCK, time.perf_counter() - t0)
                last_log = time.perf_counter()
            time.sleep(2)
        if predict_failures >= 3:
            msg = f"FLUX worker failed {predict_failures} warm-up calls"
        elif self.worker is None or self.worker.poll() is not None:
            msg = f"FLUX worker exited (code {None if self.worker is None else self.worker.returncode})"
        else:
            msg = f"FLUX worker did not come up within {FLUX_WAIT_SEC:.0f}s"
        if REQUIRE_FLUX:
            raise RuntimeError(msg)
        log.error("%s; serving MolmoBot only", msg)
        if self.worker is not None and self.worker.poll() is None:  # free its GPU memory before MolmoBot loads
            self.worker.terminate()
            try:
                self.worker.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.worker.kill()
                self.worker.wait(timeout=30)
            log.info("stopped the FLUX worker (exit code %s)", self.worker.returncode)

    def prepare_session(self, params: dict[str, Any]) -> Session:
        fps, execute = float(params["fps"]), int(params["execute"])
        rtc = bool(params.get("rtc", mb.RTC))
        if not 0 < fps <= 60 or not 1 <= execute <= 16:
            raise ValueError("fps in (0, 60], execute in [1, 16]")
        return RouterSession(self, client_stack(fps, execute, rtc), {"fps": fps, "execute": execute, "rtc": rtc},
                             fps, execute, rtc)

    def close(self) -> None:
        if self.mb is not None:
            self.mb.close()
        if self.worker is not None and self.worker.poll() is None:
            self.worker.terminate()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s", stream=sys.stdout)
    token = os.environ.get("AUTH_TOKEN") or None
    server = mb.ConcurrentModelServer(RouterModel, auth_token=token)
    log.info("serving router (MolmoBot + FLUX) on 0.0.0.0:%d (auth=%s, force=%s, default=%s)", mb.PORT,
             "token" if token else "open", FORCE or "-", DEFAULT_ENGINE)
    server.serve([WebsocketWire(ServedHostPort("0.0.0.0", mb.PORT))])


if __name__ == "__main__":
    main()

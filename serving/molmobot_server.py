"""Serve allenai/MolmoBot-DROID over the positronic session protocol (positronic-model-server, v3).

v3 = v2 (real-time chunking with prefix inpainting) + cross-session batching:
  * the server runs MOLMOBOT_WORKERS threads instead of positronic's single worker, so the CPU side of every
    session's call (decoding, image prep, tokenisation) runs in parallel;
  * one GPU thread (`Batcher`) collects the preprocessed examples that are waiting and runs them through the
    backbone + flow sampler as ONE batch (up to MOLMOBOT_MAX_BATCH), so 12 concurrent episodes cost a few
    forward passes instead of 12 sequential ones. Requests are only batched with others that carry the same
    number of images (first call of an episode = 2 images, later calls = 4).
Env:
  MOLMOBOT_RTC=1 (default) rtc_schedule + inpainting; 0 = v1 chunked schedule.
  MOLMOBOT_WORKERS=16, MOLMOBOT_MAX_BATCH=8, MOLMOBOT_BATCH_WAIT_MS=4 (how long a lone request waits for company).
  MOLMOBOT_FLOW_STEPS=3, MOLMOBOT_FPS=15, MOLMOBOT_EXECUTE=8, MOLMOBOT_CALL_AFTER (default EXECUTE/FPS),
  MOLMOBOT_MAX_DELAY=0.8, MOLMOBOT_BLEND=0.5, MOLMOBOT_LOG_EVERY=1, MOLMOBOT_BATCH_LOG_EVERY=50.
"""
import asyncio
import logging
import math
import os
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np
import torch
from positronic_model_server.server import Model, ModelServer, Session
from positronic_model_server.server_wire import ServedHostPort
from positronic_model_server.spec import component, parallel, sequence
from positronic_model_server.websocket_wire import WebsocketWire

log = logging.getLogger("molmobot_server")

CKPT = os.environ.get("MOLMOBOT_CKPT", "/opt/molmobot/ckpt")
PORT = int(os.environ.get("MOLMOBOT_PORT", "8000"))
FPS = float(os.environ.get("MOLMOBOT_FPS", "15"))
EXECUTE = int(os.environ.get("MOLMOBOT_EXECUTE", "8"))
FLOW_STEPS = int(os.environ.get("MOLMOBOT_FLOW_STEPS", "3"))
EXTERIOR = os.environ.get("MOLMOBOT_EXTERIOR", "image.exterior")
IMAGE_BOUND = int(os.environ.get("MOLMOBOT_IMAGE_BOUND", "640"))
MAX_JOINT_DELTA = float(os.environ.get("MOLMOBOT_MAX_JOINT_DELTA", "0.2"))
MEM_FRACTION = float(os.environ.get("MOLMOBOT_MEM_FRACTION", "0"))
RTC = os.environ.get("MOLMOBOT_RTC", "1") == "1"
CALL_AFTER = float(os.environ.get("MOLMOBOT_CALL_AFTER", str(EXECUTE / FPS)))
MAX_DELAY = float(os.environ.get("MOLMOBOT_MAX_DELAY", "0.8"))
BLEND = float(os.environ.get("MOLMOBOT_BLEND", "0.5"))
LOG_EVERY = int(os.environ.get("MOLMOBOT_LOG_EVERY", "1"))
WORKERS = int(os.environ.get("MOLMOBOT_WORKERS", "16"))
MAX_BATCH = int(os.environ.get("MOLMOBOT_MAX_BATCH", "8"))
BATCH_WAIT_MS = float(os.environ.get("MOLMOBOT_BATCH_WAIT_MS", "4"))
BATCH_LOG_EVERY = int(os.environ.get("MOLMOBOT_BATCH_LOG_EVERY", "50"))
INFER_TIMEOUT = float(os.environ.get("MOLMOBOT_INFER_TIMEOUT", "20"))
FRAMES = int(os.environ.get("MOLMOBOT_FRAMES", "2"))   # 2 = current + previous frame per camera (as trained); 1 = current only

WRIST = "image.wrist"
JOINTS = "robot_state.q"
GRIP = "grip"
TASK = "task"
ACTION = "action"
OUT_JOINTS = "joints"
OUT_GRIP = "grip"
PREFIX = "action_prefix"
PREFIX_ACTIONS = "actions"
CHUNK_OFFSET = "chunk_offset_sec"
OBS_OFFSET = "observation_offset_sec"
EST_LATENCY = "estimated_latency_sec"
MEAS_LATENCY = "measured_latency_sec"

GRIPPER_QPOS_CLOSED = 0.824033
GRIPPER_ACTION_CLOSED = 255.0
DROID_IMPEDANCE = {
    "type": "impedance",
    "kq": [40.0, 30.0, 50.0, 25.0, 35.0, 25.0, 10.0],
    "kqd": [4.0, 6.0, 5.0, 5.0, 3.0, 2.0, 1.0],
    "kx": [400.0, 400.0, 400.0, 15.0, 15.0, 15.0],
    "kxd": [37.0, 37.0, 37.0, 2.0, 2.0, 2.0],
    "frame": [0.0, 0.0, -0.155, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
}


def client_stack(fps: float, execute: int, rtc: bool) -> dict[str, Any]:
    fields = [EXTERIOR, WRIST, JOINTS, GRIP, TASK] + ([EST_LATENCY, MEAS_LATENCY] if rtc else [])
    obs = sequence(
        component("select_observation_fields", mapping={k: k for k in fields}),
        component("transform_images", width=IMAGE_BOUND, height=IMAGE_BOUND, mode="bound", paths=[[EXTERIOR], [WRIST]]),
    )
    if rtc:
        action = component("joint_position_action", joints_key=OUT_JOINTS, grip_key=OUT_GRIP, num_joints=7,
                           commands_path=[PREFIX, PREFIX_ACTIONS])
        schedule = component("rtc_schedule", fps=fps, call_after_sec=CALL_AFTER,
                             latency_estimate={"statistic": "max", "last": 5, "max_sec": MAX_DELAY})
    else:
        action = component("absolute_joints_action", tgt_joints_key="robot_command.joints", tgt_grip_key="target_grip",
                           num_joints=7)
        schedule = component("chunked_schedule", fps=fps, horizon_sec=execute / fps)
    act = sequence(component("set_control_mode", mode=DROID_IMPEDANCE), action)
    return sequence(schedule, parallel(obs, act), component("encode_images", quality=90))


def _finite(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


@torch.no_grad()
def generate_actions_inpainted(model, model_inputs: dict[str, Any], num_steps: int,
                               prefix: torch.Tensor | None, weights: torch.Tensor | None) -> torch.Tensor:
    """MolmoBot's `generate_actions` with per-sample prefix inpainting.

    prefix: (B, P, D) normalized planned actions aligned to rows 0..P-1 of the new chunk, weights: (B, P, 1) in
    [0, 1]. Rows with weight 1 end exactly on the prefix; weight 0 rows are free (used to pad samples whose
    own prefix is shorter than P, and samples without any prefix).
    """
    states = model_inputs.pop("states")
    encoder_attention_mask = model._get_encoder_attention_mask(model_inputs["input_ids"], model_inputs.get("attention_mask"))
    _, layer_states = model._run_backbone(collect_layer_hidden_states=True, output_hidden_states=False, **model_inputs)
    if layer_states is None:
        raise RuntimeError("backbone returned no layer states")
    layer_states = model._select_layer_states(layer_states)
    states = model.adapt_state_based_on_mode(states)
    batch_size = layer_states[0].shape[0]
    device = layer_states[0].device
    x = torch.randn((batch_size, model.config.action_horizon, model.config.action_dim), device=device)
    p = 0
    if prefix is not None and prefix.shape[1] > 0:
        p = prefix.shape[1]
        prefix = prefix.to(device=device, dtype=x.dtype)
        w = weights.to(device=device, dtype=x.dtype)
    dt = 1.0 / num_steps
    for i in range(num_steps):
        t = i / num_steps
        velocity = model.action_expert(
            x, torch.full((batch_size,), t, device=device), layer_states,
            encoder_attention_mask=encoder_attention_mask, state_embeddings=states, states_mode=model.config.states_mode,
        ).to(x.dtype)
        if p:
            a_hat = x[:, :p] + (1.0 - t) * velocity[:, :p]
            a_mix = w * prefix + (1.0 - w) * a_hat
            velocity = velocity.clone()
            velocity[:, :p] = (a_mix - x[:, :p]) / (1.0 - t)
        x = x + dt * velocity
    return x


class _Item:
    __slots__ = ("example", "n_images", "prefix", "weights", "future", "queued")

    def __init__(self, example, n_images, prefix, weights):
        self.example, self.n_images, self.prefix, self.weights = example, n_images, prefix, weights
        self.future: Future = Future()
        self.queued = time.perf_counter()


class Batcher:
    """One GPU thread that runs the waiting requests of all sessions as a single batch."""

    def __init__(self, agent, max_batch: int = MAX_BATCH, wait_ms: float = BATCH_WAIT_MS):
        self.agent = agent
        self.max_batch = max_batch
        self.wait_s = wait_ms / 1e3
        self._cv = threading.Condition()
        self._queue: deque[_Item] = deque()
        self.batches = 0
        self.items = 0
        self._gpu_ms = 0.0
        self._wait_ms = 0.0
        self._sizes: dict[int, int] = {}
        self._thread = threading.Thread(target=self._loop, name="gpu-batcher", daemon=True)
        self._thread.start()

    def submit(self, example, n_images: int, prefix: np.ndarray | None, weights: np.ndarray | None) -> Future:
        item = _Item(example, n_images, prefix, weights)
        with self._cv:
            self._queue.append(item)
            self._cv.notify()
        return item.future

    def _take(self) -> list[_Item]:
        with self._cv:
            while not self._queue:
                self._cv.wait()
            if self.wait_s > 0 and len(self._queue) < self.max_batch:
                self._cv.wait(timeout=self.wait_s)          # let near-simultaneous arrivals join this batch
            key = self._queue[0].n_images
            batch: list[_Item] = []
            skipped: list[_Item] = []
            while self._queue and len(batch) < self.max_batch:
                item = self._queue.popleft()
                (batch if item.n_images == key else skipped).append(item)
            self._queue.extendleft(reversed(skipped))     # keep the others, in order, for the next batch
            return batch

    def _loop(self) -> None:
        while True:
            batch = self._take()
            t0 = time.perf_counter()
            try:
                results = self.run_batch([b.example for b in batch], [b.prefix for b in batch], [b.weights for b in batch])
            except Exception as error:  # noqa: BLE001
                log.exception("batch of %d failed", len(batch))
                if len(batch) > 1 and "out of memory" in str(error).lower():
                    torch.cuda.empty_cache()
                    for item in batch:                      # degrade to one at a time rather than fail 8 episodes
                        try:
                            item.future.set_result(self.run_batch([item.example], [item.prefix], [item.weights])[0])
                        except Exception as single:  # noqa: BLE001
                            item.future.set_exception(single)
                else:
                    for item in batch:
                        item.future.set_exception(error)
                continue
            for item, result in zip(batch, results):
                item.future.set_result(result)
            self.batches += 1
            self.items += len(batch)
            self._gpu_ms += (time.perf_counter() - t0) * 1e3
            self._wait_ms += sum((t0 - b.queued) * 1e3 for b in batch)
            self._sizes[len(batch)] = self._sizes.get(len(batch), 0) + 1
            if BATCH_LOG_EVERY and self.batches % BATCH_LOG_EVERY == 0:
                log.info("batches %d items %d mean_size %.2f gpu %.0fms/batch queue_wait %.0fms/item sizes %s",
                         self.batches, self.items, self.items / self.batches, self._gpu_ms / self.batches,
                         self._wait_ms / self.items, dict(sorted(self._sizes.items())))

    def run_batch(self, examples: list[dict], prefixes: list[np.ndarray | None],
                  weights: list[np.ndarray | None]) -> list[np.ndarray]:
        """Collate preprocessed examples, sample one chunk per example, return unnormalized (16, 8) arrays."""
        agent = self.agent
        from olmo.torch_util import move_to_device

        batch = move_to_device(agent.collator(examples), agent.device)
        model_inputs = {k: batch.get(k) for k in ("input_ids", "attention_mask", "position_ids", "response_mask", "images",
                                                   "image_masks", "token_pooling", "low_res_token_pooling", "states")}
        model_inputs = {k: v for k, v in model_inputs.items() if v is not None}
        n = len(examples)
        p_max = max((0 if p is None else len(p) for p in prefixes), default=0)
        pf = wt = None
        if p_max:
            dim = prefixes[next(i for i, p in enumerate(prefixes) if p is not None)].shape[1]
            pf = torch.zeros((n, p_max, dim), dtype=torch.float32)
            wt = torch.zeros((n, p_max, 1), dtype=torch.float32)
            for i, (p, w) in enumerate(zip(prefixes, weights)):
                if p is not None and len(p):
                    pf[i, :len(p)] = torch.from_numpy(p)
                    wt[i, :len(p), 0] = torch.from_numpy(w)
        with torch.no_grad():
            if agent.use_bfloat16:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    actions = generate_actions_inpainted(agent.model, model_inputs, agent.num_flow_steps, pf, wt)
            else:
                actions = generate_actions_inpainted(agent.model, model_inputs, agent.num_flow_steps, pf, wt)
        actions_np = actions.float().detach().cpu().numpy()
        out = np.asarray(agent._unnormalize_action(actions_np), dtype=np.float32)
        return [out[i] for i in range(n)]


class MolmoBotSession(Session):
    def __init__(self, agent, batcher: Batcher, stack, metadata, fps: float, rtc: bool):
        super().__init__(stack, metadata=metadata)
        self.agent = agent
        self.batcher = batcher
        self.fps = fps
        self.rtc = rtc
        self.prev: dict[str, np.ndarray] | None = None   # frames of the previous call = OBS_STEP_DELTA steps ago
        self.calls = 0
        post = agent.action_postprocessor
        self.normalizer = None if post is None else post._get_normalizer(post.action_normalizers, agent.norm_repo_id)

    @staticmethod
    def _frame(obs, key):
        img = np.asarray(obs[key])
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"{key}: expected HWC RGB, got {img.shape}")
        return img if img.dtype == np.uint8 else np.clip(img, 0, 255).astype(np.uint8)

    def _prefix(self, obs) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, Any]]:
        """The planned actions aligned to this chunk (model units, normalized) and their conditioning weights."""
        info: dict[str, Any] = {"meas": _finite(obs.get(MEAS_LATENCY)), "est": _finite(obs.get(EST_LATENCY)) or 0.0}
        plan = obs.get(PREFIX) or {}
        rows = plan.get(PREFIX_ACTIONS) or []
        info["plan"] = len(rows)
        if not rows:
            return None, None, info
        obs_offset = _finite(plan.get(OBS_OFFSET)) or 0.0
        # The prefix starts with the action running at the observation; prefix[k] is due about k / fps after it.
        skipped = max(0, math.floor(round(-obs_offset * 1e9) * self.fps / 1e9))
        rows = rows[skipped:]
        horizon = self.agent.action_horizon
        if len(rows) > horizon:
            rows = rows[:horizon]
        if not rows:
            return None, None, info
        raw = np.zeros((len(rows), 8), dtype=np.float32)
        for k, r in enumerate(rows):
            raw[k, :7] = np.asarray(r[OUT_JOINTS], dtype=np.float32).reshape(7)
            raw[k, 7] = float(np.asarray(r[OUT_GRIP], dtype=np.float32).reshape(-1)[0]) * GRIPPER_ACTION_CLOSED
        if not np.isfinite(raw).all():
            raise ValueError("action_prefix holds non-finite values")
        norm = raw if self.normalizer is None else np.asarray(self.normalizer.normalize(raw), dtype=np.float32)
        frozen = min(len(rows), math.ceil(round(info["est"] * 1e9) * self.fps / 1e9))
        blend = math.ceil(BLEND * self.fps)
        w = np.zeros(len(rows), dtype=np.float32)
        w[:frozen] = 1.0
        for k in range(frozen, min(len(rows), frozen + blend)):
            w[k] = 1.0 - (k - frozen + 1) / (blend + 1)
        info.update(skipped=skipped, used=len(rows), frozen=frozen)
        return norm, w, info

    def preprocess(self, images, task: str, state: np.ndarray) -> tuple[dict, int]:
        """The CPU half of `SynthManipMolmoInferenceWrapper.get_action_chunk` (runs in the calling worker thread)."""
        agent = self.agent
        imgs = agent._prepare_images(images)
        st = agent._prepare_state(state)
        example = {"style": "demo", "question": task, "image": imgs if len(imgs) > 1 else imgs[0]}
        if st is not None:
            example["state"] = st
        return agent.preprocessor(example), len(imgs)

    def infer(self, obs: dict[str, Any]) -> list[dict[str, np.ndarray]]:
        t0 = time.perf_counter()
        if EXTERIOR not in obs:
            raise KeyError(f"{EXTERIOR} missing; observation has {sorted(k for k in obs if k.startswith('image.'))}")
        cur = {EXTERIOR: self._frame(obs, EXTERIOR), WRIST: self._frame(obs, WRIST)}
        images = []
        for cam in (EXTERIOR, WRIST):              # camera order of the reference: exterior then wrist
            if FRAMES > 1 and self.prev is not None:
                images.append(self.prev[cam])     # t - OBS_STEP_DELTA
            images.append(cur[cam])               # t
        q = np.asarray(obs[JOINTS], dtype=np.float32).reshape(7)
        grip = float(np.asarray(obs[GRIP], dtype=np.float32).reshape(-1)[0])
        state = np.concatenate([q, [grip * GRIPPER_QPOS_CLOSED]]).astype(np.float32)
        task = str(obs.get(TASK, "") or "")

        prefix, weights, info = self._prefix(obs) if self.rtc else (None, None, {})
        example, n_images = self.preprocess(images, task, state)
        t1 = time.perf_counter()
        chunk = self.batcher.submit(example, n_images, prefix, weights).result(timeout=INFER_TIMEOUT)   # (16, 8)
        if not self.rtc:
            chunk = chunk[:EXECUTE]

        # DROID safety clamp, as the reference wrapper: no joint moves more than MAX_JOINT_DELTA per step.
        ref = q
        out = []
        for a in chunk:
            joints = a[:7].copy()
            delta = joints - ref
            scale = np.max(np.abs(delta)) / MAX_JOINT_DELTA
            if scale > 1.0:
                joints = ref + delta / scale
            ref = joints
            grip_cmd = 1.0 if a[7] > GRIPPER_ACTION_CLOSED / 2 else 0.0   # reference clamps to 0 / 255
            if self.rtc:
                out.append({OUT_JOINTS: joints.astype(np.float32), OUT_GRIP: np.array([grip_cmd], dtype=np.float32)})
            else:
                out.append({ACTION: np.concatenate([joints, [grip_cmd]]).astype(np.float32)})
        self.prev = cur
        self.calls += 1
        if LOG_EVERY and self.calls % LOG_EVERY == 0:
            meas = info.get("meas")
            log.info("call %d meas=%s est=%.3f plan=%d used=%s frozen=%s pre=%.0fms model=%.0fms", self.calls,
                     "-" if meas is None else f"{meas:.3f}", info.get("est", 0.0), info.get("plan", 0),
                     info.get("used", "-"), info.get("frozen", "-"), (t1 - t0) * 1e3, (time.perf_counter() - t0) * 1e3)
        return out


class MolmoBotModel(Model):
    def __init__(self):
        super().__init__(
            parameters={"fps": FPS, "execute": EXECUTE, "rtc": RTC},
            metadata={"checkpoint_id": "allenai/MolmoBot-DROID", "checkpoint_path": CKPT, "exterior_view": EXTERIOR,
                      "flow_steps": FLOW_STEPS, "rtc": RTC, "call_after_sec": CALL_AFTER, "max_delay_sec": MAX_DELAY,
                      "blend_sec": BLEND, "workers": WORKERS, "max_batch": MAX_BATCH, "frames": FRAMES},
        )
        from olmo.models.molmobot.inference_wrapper import SynthManipMolmoInferenceWrapper
        if not torch.cuda.is_available():
            raise RuntimeError("MolmoBot found no CUDA GPU")
        if MEM_FRACTION > 0:
            torch.cuda.set_per_process_memory_fraction(MEM_FRACTION)
        t0 = time.perf_counter()
        self.agent = SynthManipMolmoInferenceWrapper(checkpoint_path=CKPT, num_flow_steps=FLOW_STEPS)
        log.info("loaded %s in %.0fs; config %s; rtc=%s call_after=%.3f max_delay=%.2f blend=%.2f workers=%d max_batch=%d",
                 CKPT, time.perf_counter() - t0, self.agent.config, RTC, CALL_AFTER, MAX_DELAY, BLEND, WORKERS, MAX_BATCH)
        self.batcher = Batcher(self.agent)
        self._warm()

    def _warm(self):
        s = MolmoBotSession(self.agent, self.batcher, client_stack(FPS, EXECUTE, RTC), {}, FPS, RTC)
        view = np.zeros((360, 640, 3), dtype=np.uint8)
        q = np.array([0, -0.7, 0, -2.356, 0, 1.571, 0], np.float32)
        obs = {EXTERIOR: view, WRIST: view, JOINTS: q, GRIP: 0.0, TASK: "pick up the cup"}
        if RTC:
            obs.update({EST_LATENCY: 0.0, MEAS_LATENCY: None,
                        PREFIX: {PREFIX_ACTIONS: [], CHUNK_OFFSET: 0.0, OBS_OFFSET: 0.0}})
        for i in range(3):
            t0 = time.perf_counter()
            out = s.infer(obs)
            log.info("warm-up call %d: %.0f ms (%d rows)", i, (time.perf_counter() - t0) * 1e3, len(out))
            if RTC:   # the next warm-up call carries a plan, as every call after the first does on the client
                obs[PREFIX] = {PREFIX_ACTIONS: out[EXECUTE:], CHUNK_OFFSET: EXECUTE / FPS, OBS_OFFSET: -0.01}
                obs[EST_LATENCY] = 0.4
                obs[MEAS_LATENCY] = 0.35
        # Batched warm-up at the full batch size: allocator and kernels settle before the first real burst.
        images = [view] * (2 * FRAMES)
        state = np.concatenate([q, [0.0]]).astype(np.float32)
        example, n_images = s.preprocess(images, "pick up the cup", state)
        prefix, weights, _ = s._prefix(obs) if RTC else (None, None, {})
        for size in sorted({1, max(1, MAX_BATCH // 2), MAX_BATCH}):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            self.batcher.run_batch([example] * size, [prefix] * size, [weights] * size)
            torch.cuda.synchronize()
            log.info("warm-up batch of %d: %.0f ms, peak GPU memory %.1f GB", size, (time.perf_counter() - t0) * 1e3,
                     torch.cuda.max_memory_allocated() / 2**30)

    def prepare_session(self, params: dict[str, Any]) -> Session:
        fps, execute = float(params["fps"]), int(params["execute"])
        rtc = bool(params.get("rtc", RTC))
        if not 0 < fps <= 60 or not 1 <= execute <= 16:
            raise ValueError("fps in (0, 60], execute in [1, 16]")
        return MolmoBotSession(self.agent, self.batcher, client_stack(fps, execute, rtc),
                               {"fps": fps, "execute": execute, "rtc": rtc}, fps, rtc)


class ConcurrentModelServer(ModelServer):
    """positronic's ModelServer with a pool of WORKERS threads instead of one.

    Only `serve` changes: the worker count. Sessions' `infer` calls therefore run concurrently; the model side
    stays safe because every GPU call goes through the single `Batcher` thread.
    """

    def serve(self, wires, on_ready=None) -> None:
        if not wires:
            raise ValueError("At least one transport is required")
        if self._worker is not None:
            raise RuntimeError("This server is already running")
        with ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="model") as worker:
            self._worker = worker
            try:
                asyncio.run(self._run(wires, on_ready))
            except KeyboardInterrupt:
                log.info("Server interrupted")
            finally:
                self._worker = None
                self._stop = Future()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s", stream=sys.stdout)
    token = os.environ.get("AUTH_TOKEN") or None          # the platform sets AUTH_TOKEN; open when unset
    server = ConcurrentModelServer(MolmoBotModel, auth_token=token)
    log.info("serving MolmoBot-DROID on 0.0.0.0:%d (auth=%s, rtc=%s, flow_steps=%d, workers=%d, max_batch=%d)", PORT,
             "token" if token else "open", RTC, FLOW_STEPS, WORKERS, MAX_BATCH)
    server.serve([WebsocketWire(ServedHostPort("0.0.0.0", PORT))])


if __name__ == "__main__":
    main()

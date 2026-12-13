"""Offline test of router_server.v10.py (FLUX session path only; no GPU, no positronic, no MolmoBot).

Run:  python3 test_router_v10.py            (needs numpy and torch importable; both engines are replaced by fakes)
Checks
  1. parity: with ROUTER_PAD_FACTOR=1.15 ROUTER_PAD_MARGIN=0.3 the v10 file returns exactly the rows of the current
     serve_router/router_server.py for the same calls (first call, pass-through, slow branch, fast branch);
  2. the new default padding (1.05 / 0.10) holds 3-4 rows less at board latencies and never pads below the arrival row;
  3. a failed FLUX call (worker error or timeout) returns hold rows instead of raising, reconnects after a timeout,
     keeps the commanded gripper state, and falls back to MolmoBot only after 3 failures in a row;
  4. a hold row built with an empty plan keeps the last commanded gripper (not the measured opening).
resident_test.py does NOT cover any of this: it calls FluxClient.predict directly and never runs RouterSession.
"""
import importlib.util
import math
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CURRENT = os.path.join(HERE, "..", "..", "serve_router", "router_server.py")
V10 = os.path.join(HERE, "router_server.v10.py")


def _stubs():
    def mod(name, **kw):
        m = types.ModuleType(name)
        m.__dict__.update(kw)
        sys.modules[name] = m
        return m

    class Session:
        def __init__(self, stack, metadata=None):
            self.client_stack, self.metadata = stack, metadata

    class Model:
        def __init__(self, parameters=None, metadata=None):
            self.parameters, self.metadata = parameters, metadata or {}

    mod("positronic_model_server")
    mod("positronic_model_server.server", Model=Model, Session=Session)
    mod("positronic_model_server.server_wire", ServedHostPort=object)
    mod("positronic_model_server.spec", component=lambda *a, **k: {}, parallel=lambda *a: {}, sequence=lambda *a: {})
    mod("positronic_model_server.websocket_wire", WebsocketWire=object)

    def _finite(x):
        try:
            v = float(x)
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) else None

    class MolmoBotSession:
        def __init__(self, *a, **k):
            pass

        def infer(self, obs):
            return "MOLMOBOT"

        def close(self):
            pass

    mod("molmobot_server", EXTERIOR="image.exterior", WRIST="image.wrist", JOINTS="robot_state.q", GRIP="grip",
        TASK="task", ACTION="action", OUT_JOINTS="joints", OUT_GRIP="grip", PREFIX="action_prefix",
        PREFIX_ACTIONS="actions", OBS_OFFSET="observation_offset_sec", EST_LATENCY="estimated_latency_sec",
        MEAS_LATENCY="measured_latency_sec", MAX_JOINT_DELTA=0.2, IMAGE_BOUND=640, CALL_AFTER=8 / 15, MAX_DELAY=0.8,
        FPS=15.0, EXECUTE=8, RTC=True, LOG_EVERY=0, PORT=8000, DROID_IMPEDANCE={}, _finite=_finite,
        MolmoBotSession=MolmoBotSession, MolmoBotModel=object, ConcurrentModelServer=object)


def load(path, name, env=None):
    for k in ("ROUTER_PAD_FACTOR", "ROUTER_PAD_MARGIN", "ROUTER_FLUX_TIMEOUT", "ROUTER_FLUX_MAX_FAILS"):
        os.environ.pop(k, None)
    os.environ.update(env or {})
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Clock:
    def __init__(self):
        self.t = 100.0

    def perf_counter(self):
        return self.t


class FakeFlux:
    """Stands in for FluxClient: a deterministic chunk per call; `latency` passes on the fake clock inside predict."""
    made = 0

    def __init__(self, clock=None, script=None):
        FakeFlux.made += 1
        self.clock, self.script, self.n, self.closed = clock or FakeFlux.clock, script if script is not None else FakeFlux.script, 0, False

    def predict(self, cams, state, task):
        self.n += 1
        step = self.script.pop(0) if self.script else 0.31
        if isinstance(step, Exception):
            raise step
        self.clock.t += step
        rng = np.random.default_rng(FakeFlux.seed + self.n)
        chunk = np.zeros((32, 8), np.float32)
        chunk[:, :7] = state[:7] + np.cumsum(rng.normal(0, 0.02, (32, 7)), 0)
        chunk[:, 7] = rng.uniform(0, 1, 32)
        return chunk, step * 1e3

    def close(self):
        self.closed = True


class FakeModel:
    flux_ready, mb = True, types.SimpleNamespace(agent=None, batcher=None)
    dead = False

    class gate:
        acquire = staticmethod(lambda e: None)
        release = staticmethod(lambda e: None)

    def flux_alive(self):
        return not self.dead

    def mark_flux_dead(self):
        self.dead, self.flux_ready = True, False


def session(m, clock, script, seed=0):
    m.time = clock  # only perf_counter is used on the FLUX path
    FakeFlux.clock, FakeFlux.script, FakeFlux.seed = clock, script, seed
    m.FluxClient = FakeFlux
    return m.RouterSession(FakeModel(), {}, {}, 15.0, 8, True)


IMG = np.zeros((360, 640, 3), np.uint8)
Q0 = np.array([0, -0.7, 0, -2.356, 0, 1.571, 0], np.float32)


def obs(plan=None, meas=None, grip=0.0, q=Q0, offset=0.0, ext2=True):
    o = {"image.exterior": IMG, "image.wrist": IMG, "robot_state.q": q, "grip": grip, "task": "put the cube in the bowl"}
    if ext2:
        o["image.exterior_2"] = IMG
    if meas is not None:
        o["measured_latency_sec"] = meas
    if plan is not None:
        o["action_prefix"] = {"actions": plan, "observation_offset_sec": offset}
    return o


def same(a, b):
    return len(a) == len(b) and all(np.array_equal(x["joints"], y["joints"]) and np.array_equal(x["grip"], y["grip"])
                                    for x, y in zip(a, b))


def drive(m, latencies, rems, seed=0):
    """A session's life: first call, then for each (latency, rows left) one pass-through and one FLUX call."""
    clock = Clock()
    s = session(m, clock, list(latencies), seed)
    outs = [s.infer(obs())]
    for rem in rems:
        cur = outs[-1]
        outs.append(s.infer(obs(plan=cur[: rem + 9], meas=0.02)))        # > 8 rows left: returned unchanged
        assert same(outs[-1], cur[: rem + 9])
        outs.append(s.infer(obs(plan=cur[:rem], meas=0.02)))             # <= 8 rows left: FLUX call
    return outs, s


def main():
    _stubs()
    lat = [1.6, 0.31, 0.58, 1.17, 0.05, 0.31, 2.4, 0.10]
    rems = [5, 8, 1, 8, 3, 6, 4]

    cur = load(CURRENT, "router_current")
    v10_as_v7 = load(V10, "router_v10_v7pad", {"ROUTER_PAD_FACTOR": "1.15", "ROUTER_PAD_MARGIN": "0.3"})
    a, _ = drive(cur, lat, rems)
    b, _ = drive(v10_as_v7, lat, rems)
    assert len(a) == len(b) and all(same(x, y) for x, y in zip(a, b)), "v10 with the v7 padding differs from the current router"
    print("1. parity with the current router (v7 padding): OK,", len(a), "calls,", sum(map(len, a)), "rows")

    v10 = load(V10, "router_v10")
    assert (v10.PAD_FACTOR, v10.PAD_MARGIN, v10.FLUX_TIMEOUT, v10.FLUX_MAX_FAILS) == (1.05, 0.10, 12.0, 3)
    for L, rem in [(0.31, 5), (0.42, 5), (0.58, 5), (1.17, 4), (2.4, 8)]:
        res = []
        for m in (cur, v10):
            clock = Clock()
            s = session(m, clock, [0.5, L])
            first = s.infer(obs())
            out = s.infer(obs(plan=first[:rem], meas=0.02))
            hold = len(out) - rem - (32 - rem)          # rows between the end of the plan and the first chunk row
            arrival = math.ceil((L + 0.08) * 15)        # row due when the answer arrives (80 ms = board p99 overhead)
            assert rem + hold >= arrival, (L, rem, hold, arrival)
            assert same(out[:rem], first[:rem]) and all(same([r], [out[rem - 1]]) for r in out[rem:rem + hold])
            res.append(hold)
        print(f"2. latency {L:.2f}s, {rem} rows left: hold rows v7 {res[0]} -> v10 {res[1]}")
        assert res[1] < res[0]

    # 3a. worker error: hold, then recover on the next call
    clock = Clock()
    s = session(v10, clock, [0.5, RuntimeError("FLUX worker: CUDA out of memory"), 0.31])
    first = s.infer(obs())
    plan = [dict(r) for r in first[:4]]
    plan[-1] = {"joints": plan[-1]["joints"], "grip": np.array([1.0], np.float32)}   # gripper commanded closed
    out = s.infer(obs(plan=plan, meas=0.02, grip=0.2))                               # measured opening says "open"
    assert len(out) == 8 and same(out[:4], plan) and all(same([r], [plan[-1]]) for r in out[4:]), "hold rows wrong"
    assert s.engine == "flux" and s._flux_fails == 1
    out2 = s.infer(obs(plan=out[:3], meas=0.02, grip=0.2))
    assert len(out2) > 20 and s._flux_fails == 0 and s.flux_calls == 2
    print("3a. worker error -> 8 hold rows with the commanded gripper, next call normal: OK")

    # 3b. timeout: new connection, old one closed
    clock = Clock()
    s = session(v10, clock, [0.5, TimeoutError("FLUX worker answered nothing within 12s (predict)"), 0.31])
    first = s.infer(obs())
    old, made = s.flux, FakeFlux.made
    out = s.infer(obs(plan=first[:2], meas=0.02))
    assert old.closed and s.flux is not old and FakeFlux.made == made + 1 and len(out) == 8 and s.engine == "flux"
    print("3b. timeout -> reconnect + hold rows: OK")

    # 3c. empty plan when the call fails: hold at the measured joints with the last commanded gripper
    clock = Clock()
    s = session(v10, clock, [0.5, RuntimeError("FLUX worker: x")])
    s.infer(obs())
    s._last_grip_cmd = 1.0
    q = Q0 + 0.1
    out = s.infer(obs(plan=[], meas=0.02, grip=0.2, q=q))
    assert len(out) == 8 and all(np.array_equal(r["joints"], q) and r["grip"][0] == 1.0 for r in out)
    print("3c. empty plan + failure -> hold at q, gripper stays closed: OK")

    # 3d. three failures in a row: MolmoBot takes over (as the current router does after the first one)
    clock = Clock()
    s = session(v10, clock, [0.5] + [RuntimeError("FLUX worker: x")] * 3)
    first = s.infer(obs())
    r1 = s.infer(obs(plan=first[:4], meas=0.02))
    r2 = s.infer(obs(plan=r1[:4], meas=0.02))
    assert s.engine == "flux" and len(r2) == 8
    r3 = s.infer(obs(plan=r2[:4], meas=0.02))
    assert r3 == "MOLMOBOT" and s.engine == "molmobot" and s.model.dead
    print("3d. 3 failures in a row -> MolmoBot fallback: OK")

    # 3e. dead worker: fallback at once
    clock = Clock()
    s = session(v10, clock, [0.5, RuntimeError("FLUX worker: x")])
    first = s.infer(obs())
    s.model.dead = True
    assert s.infer(obs(plan=first[:4], meas=0.02)) == "MOLMOBOT"
    print("3e. failure with a dead worker -> MolmoBot at once: OK")

    # 4. slow branch with an empty plan (arm ran dry) keeps the commanded gripper; the current router opens it
    for m, want in ((cur, 0.0), (v10, 1.0)):
        clock = Clock()
        s = session(m, clock, [0.5, 0.31])
        first = s.infer(obs())
        if hasattr(s, "_last_grip_cmd"):
            s._last_grip_cmd = 1.0
        out = s.infer(obs(plan=[], meas=0.02, grip=0.3))       # closed on a thick object: measured 0.3
        n_hold = len(out) - 32
        assert n_hold > 0 and all(r["grip"][0] == want for r in out[:n_hold]), (m.__name__, [r["grip"][0] for r in out[:n_hold]])
    print("4. empty-plan hold: current router commands OPEN (latent bug, 0 cases in the board logs), v10 keeps CLOSED: OK")

    # 5. one-exterior simulator (MolmoSpaces lab) still routes and runs
    clock = Clock()
    s = session(v10, clock, [0.5])
    assert len(s.infer(obs(ext2=False))) == 32 and s.engine == "flux"
    print("5. session without image.exterior_2: OK")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()

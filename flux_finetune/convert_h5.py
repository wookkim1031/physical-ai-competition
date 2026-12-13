#!/usr/bin/env python3
"""Convert robolab_expert .h5 demos into a compact, h5py-free episode format for FLUX fine-tuning.

Per episode -> <out>/<task>__<file stem>/
  meta.json      instruction, task, n frames, fps, camera names, source file
  arrays.npz     state (N, 8) = 7 joint positions [rad] + gripper closed fraction; action (N, 8) = applied joint
                 targets + gripper command (0 open, 1 closed)
  <cam>.jpg.bin  the JPEG frames as stored by the expert, concatenated; <cam>.idx.npy (N+1,) byte offsets

Usage: python convert_h5.py <out_dir> <h5 or dir> [...]   (dirs are searched recursively; default only success/)
A run directory with summary.jsonl is filtered by that summary (see TERM_OK); other inputs are taken as given.
"""
import json, os, sys
from pathlib import Path

import h5py
import numpy as np

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
# A demo is good when RoboLab's subtask score is 1, or, for the tasks below, when the task's own success
# termination fired: their subtask is pick_and_place INTO a closed box, which can never score although the
# object ends on top as instructed (checked on camera frames, 7 Dec).
TERM_OK = {"ButterAboveRaisinTaskJokiRand", "MustardAboveRaisinTaskJokiRand"}
files = []
for a in sys.argv[2:]:
    p = Path(a)
    summ = p / "summary.jsonl"
    if p.is_dir() and summ.exists():
        good = set()
        for line in summ.read_text().splitlines():
            r = json.loads(line)
            if "file" not in r or "score" not in r:
                continue
            term = r.get("term_success", r.get("success", False))
            if r["score"] >= 0.999 or (r["task"] in TERM_OK and term):
                good.add(Path(r["file"]).relative_to(Path(r["file"]).parents[2]))  # kind/task/epXXX.h5
        files += sorted(p / g for g in good if (p / g).exists())
        print(f"{p}: {len(good)} good demos by summary")
    else:
        files += sorted(p.rglob("*.h5")) if p.is_dir() else [p]
n_ok = 0
for f in files:
    with h5py.File(f, "r") as h:
        at = dict(h.attrs)
        if abs(float(at["control_dt"]) - 1 / 15) > 1e-6:
            print("skip (not 15 Hz)", f); continue
        n = h["action"].shape[0]
        if n < 34:
            print("skip (too short)", f, n); continue
        cams = json.loads(at["cameras"])
        state = np.concatenate([h["joint_pos"][()], h["grip"][()][:, None]], 1).astype(np.float32)
        action = h["action"][()].astype(np.float32)
        assert state.shape == (n, 8) and action.shape == (n, 8), (state.shape, action.shape)
        assert np.isfinite(state).all() and np.isfinite(action).all()
        d = out / f"{at['task']}__{f.stem}"; d.mkdir(exist_ok=True)
        np.savez(d / "arrays.npz", state=state, action=action)
        for cam in cams:
            blobs = [bytes(b) for b in h[f"images/{cam}"][()]]
            assert all(b[:2] == b"\xff\xd8" for b in blobs), "expected JPEG frames"
            idx = np.zeros(n + 1, np.int64); idx[1:] = np.cumsum([len(b) for b in blobs])
            (d / f"{cam}.jpg.bin").write_bytes(b"".join(blobs)); np.save(d / f"{cam}.idx.npy", idx)
        meta = {"instruction": str(at["instruction"]), "variants": str(at.get("instruction_variants", "")),
                "task": str(at["task"]), "n": int(n), "fps": 15, "cameras": cams,
                "image_size": json.loads(at["image_size"]), "source": str(f), "success": bool(at["success"])}
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        n_ok += 1
print(f"converted {n_ok} of {len(files)} episodes into {out}")

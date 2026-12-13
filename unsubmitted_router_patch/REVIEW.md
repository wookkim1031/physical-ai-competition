# Serving review, 13 Dec 2026 (router image, no retraining)

Written 01:10-02:30 UTC. Nothing was submitted, pushed, or started on a cluster. No existing file was changed.

Files next to this review:
- `router_server.v10.py`: drop-in for `/opt/molmobot/router_server.py` (based on `serve_router/router_server.py`).
- `router_server.v10.diff`: the same as a unified diff (117 lines).
- `test_router_v10.py`: offline test of the FLUX session path with fake engines. Run on the Mac: all checks pass.

Evidence used: the board policy logs and result files in `analysis_1213/raw/` (v7 x3, v8, MolmoBot-only, v9 x3 as far as
downloaded), `SUBMISSIONS.md`, `PLAN-robolab.md`, and the code.

## 1. What the board logs say (this changes several premises)

1. **FLUX is not 2.2 s per call on the board.** 2.22 s is the resident test (6 threads calling back to back into a
   batch-1 queue: 6 x 0.37 s). On the board the worker takes 0.29-0.33 s alone; per-call totals are p50 0.31-0.59 s,
   p90 0.5-1.2 s, max 2.5 s over about 45,000 logged call lines (the group logs of one run overlap, so fewer
   distinct calls). No call came near the 15 s limit. There are 0 errors or warnings
   in any router run.
2. **FLUX never batches**: `sizes {1: N}` in every run (the image sets `FLUX_MAX_BATCH=1 FLUX_BUCKETS=1`). Queue wait
   is 30-270 ms per item. Latency is highest (p50 0.5-0.6 s) while MolmoBot episodes share the GPU.
3. **The router does not see 1280x720.** The client stack bounds images to 640, so RoboLab arrives as 640x360, the
   same size as MolmoSpaces lab (log: `session engine=flux (image 640x360)` for both). Image size cannot separate
   RoboLab from MolmoSpaces lab. The only candidate I found is the camera set: MolmoSpaces lab runs with one exterior
   side (`molmo.exterior_sides = ['left']`), so `image.exterior_2` should be absent there; RoboLab's default set has
   both shoulders. This is read from the positronic adapter code, not confirmed on board frames.
4. **The arm stands still 17-30 % of every FLUX episode.** Each FLUX call returns `plan + hold rows + chunk`. The
   client has about 5 plan rows left when it calls; the router pads to `1.15 x latency + 0.3 s`. Measured per call
   (hold rows = `pad - kept` in the log):

   | run, group | calls | latency p50 / mean / p90 (s) | still rows per call | share of the episode clock |
   |---|---|---|---|---|
   | v7c robolab.stage_2 | 3356 | 0.32 / 0.36 / 0.53 | 6.2 | 19 % |
   | v7c robolab.lab_v5 | 7157 | 0.32 / 0.46 / 0.82 | 8.0 | 23 % |
   | v7c molmo.lab_v5 | 3409 | 0.58 / 0.66 / 1.16 | 11.7 | 30 % |
   | v8 molmo.lab_v5 | 3937 | 0.50 / 0.59 / 1.03 | 10.5 | 28 % |
   | v9a molmo.lab_v5 | 4560 | 0.31 / 0.41 / 0.61 | 7.3 | 21 % |
   | v9b molmo.lab_v5 | 3937 | 0.42 / 0.49 / 0.80 | 8.7 | 24 % |

   The answer reaches the client only 15-40 ms after the call returns (`meas` on the no-GPU calls: p50 15-37 ms,
   p99 31-79 ms, max 150 ms). So of those still rows, 3-4 per call are pure over-padding; the rest is the latency
   itself (the plan runs out before the answer arrives).
5. **Run-to-run noise is larger than every serving effect discussed so far.** Same image, three runs (v7):

   | group | v7a | v7b | v7c | v8 | v9a | v9b | v9c | MolmoBot only |
   |---|---|---|---|---|---|---|---|---|
   | molmo.stage_2 | 76 | 74 | 74 | 82 | 82 | 72 | 68 | 70 |
   | molmo.lab_v5 | 47.3 | 41.8 | 34.5 | 29.1 | 47.3 | 32.7 | - | 9.1 |
   | robolab.stage_2 | 58.7 | 55.2 | 59.0 | 54.7 | - | - | - | 24.2 |
   | robolab.lab_v5 | 49.1 | 41.8 | 41.8 | 47.3 | - | - | - | 23.6 |

   (v9 RoboLab results were not in `analysis_1213/raw` when I read it.) molmo.lab moves 13 points between identical
   v7 runs; robolab.lab 7 points.
6. **Where time runs out.** Episodes end at success (successes use a median 20-30 % of their limit, p90 50-70 %).
   Every failed MolmoSpaces lab episode and about half of the failed RoboLab lab episodes run to the limit; RoboLab
   stage_2 failures also run to the limit (logged as limit minus 10 s), many with partial credit (0.25-0.67).

## 2. Question 1: gripper hysteresis per group. Recommendation: do not ship it

What v8 changed (diff v7 -> v8): only `_rows_from_chunk`. Close above 0.6, open below 0.3, a new state is kept for at
least 8 rows; the counter `_grip_since` lives on the session. MolmoBot path identical. Two small flaws in that code:
the dwell counter counts rows generated, not rows executed (rows the client later drops still count), and on the first
call the initial state comes from the measured opening.

Is "ON for RoboLab, OFF for MolmoSpaces lab" sound? No, on two counts.
- **The evidence for RoboLab is not there.** v8 robolab.lab 47.3 lies inside the v7 range (41.8-49.1; v7a scored 49.1
  without hysteresis). v8 robolab.stage_2 54.7 is below all three v7 runs (55.2-59.0). Task-level, v8 against each v7
  run: robolab.lab 4/5, 8/5, 7/4 better/worse; two v7 runs against each other give 11/7 and 9/5. The CLAIX paired
  check gave 1.87 vs 1.90. Only the 12-episode sweep (0.469 vs 0.171) favours it.
- **The evidence against it on MolmoSpaces lab is weak too.** v8 29.1 is the lowest, but v7c scored 34.5 and v9b 32.7
  without it. v8 is below all three v7 runs on 4 of 55 tasks and above all three on 0.
- And the router cannot tell the groups apart by image size (finding 3).

Expected gain of the split: about 0, with a real chance of a small loss on robolab.stage_2. If you still want the knob,
key it on `EXT2 in obs` at `_choose` time (store thresholds on the session, default = off for both), not on image
size, and treat it as untested. I did not put it into the patch.

## 3. Proposals, ranked

### P1. Trim the hold padding (the only change with a measurable mechanical effect). In the patch

- Where: `router_server.py`, constants `PAD_FACTOR` / `PAD_MARGIN`, used in `RouterSession._infer_flux`
  (`n_pad = ceil((PAD_FACTOR * latency + PAD_MARGIN) * fps)`).
- Change: defaults 1.15 / 0.3 -> **1.05 / 0.10**. Env `ROUTER_PAD_FACTOR=1.15 ROUTER_PAD_MARGIN=0.3` restores v7.
- Effect, replayed on the logged latencies: still rows per call drop by 3-4 (e.g. robolab.stage_2 6.2 -> 3.1,
  molmo.lab v7c 11.7 -> 7.8); the still share of the clock falls by about 8 points in every FLUX group
  (19 -> 10 %, 23 -> 15 %, 30 -> 22 %). The arm does about 10 % more per second of episode.
- Which groups: molmo.lab_v5, robolab.stage_2, robolab.lab_v5 (160 of 210 episodes). MolmoBot path untouched.
- Expected score gain: **small and not provable today.** It helps only episodes that are short of time: late
  successes and partial-credit RoboLab tasks. My guess is 0 to +1.5 points on the FLUX groups, well inside one run's
  noise. The earlier MolmoBot result ("+20 mostly from the arm no longer running dry") points the same way, but those
  were 21-47 s episodes; here limits are 60-250 s.
- Risk: low. If the answer arrives after the padded slot, the client drops the first chunk rows (a small jump in the
  joint target). With a 80 ms transport allowance (the observed p99) this happens in 0.0 % of the logged calls.
  The chunk content and its alignment to the plan are unchanged.
- Test: `test_router_v10.py` (parity with v7 padding, hold-row counts, pad never below the arrival row): passes.
  End to end: one RoboLab episode on CLAIX with the file bind-mounted (section 5). Otherwise board only.

### P2. A failed or slow FLUX call must not cost the run. In the patch

Bugs in the current code (none has fired on the board so far):
- `FluxClient._call` raises `TimeoutError`, which is an `OSError`, so `RouterSession.infer` treats one slow call as
  "worker lost", calls `mark_flux_dead()` and sends **every later session of the run to MolmoBot** (RoboLab 24 %
  instead of 55-59 %, MolmoSpaces lab 9 % instead of 35-47 %).
- `ROUTER_FLUX_TIMEOUT` is 30 s, above the board's 15 s limit, so the platform fails the call before the router reacts.
- A worker-side error (`{"error": ...}`, e.g. CUDA OOM under the 10.5 GB cap) becomes `RuntimeError`, which `infer`
  does not catch: the session's call raises.
- After a timeout the late reply stays unread on the connection; a later call would read it as its own answer.

Change (`_infer_flux`, new `_flux_failed`, `_hold_row`, `_sent`): on `TimeoutError` / `RuntimeError` return the rest
of the plan plus hold rows (8 rows in total, so the next call asks FLUX again), open a new connection after a
timeout, and fall back to MolmoBot only after `ROUTER_FLUX_MAX_FAILS=3` failures in a row or when the worker process
is gone. Timeout default 12 s.
- Expected gain: 0 in a normal run; insurance against losing three groups to one bad call.
- Risk: low; the new code runs only on a failure. Covered by tests 3a-3e.

### P3. Hold rows keep the commanded gripper (latent bug). In the patch

`hold = plan[-1] if plan else {q, 1.0 if grip > 0.5 else 0.0}` uses the measured opening when the plan is empty. A
gripper closed on a thick object reads below 0.5, so the hold rows would command "open" and drop it. In the board logs
`plan=0` occurs only on first calls (never on a later call), so this has not cost anything yet; it would fire
if latency grew. Fix: remember the last commanded gripper (`_last_grip_cmd`). Test 4 shows the old and new behaviour.

### P4. One log line per session with image keys, shapes, gripper value and instruction. In the patch

No score effect. It settles finding 3 (is `image.exterior_2` present per group) and shows the instruction texts,
which the logs do not contain today. Wrapped in try/except.

### Not recommended for today (board would be the only test)

- **Earlier replanning (`ROUTER_FLUX_REPLAN_ROWS` 8 -> 12).** With P1 it would remove most of the remaining dry rows
  (the plan would usually cover the latency). Cost: about 1.3-1.45x more FLUX calls on a GPU that already queues, and
  the R1 sweep scored 16 and 24 lower (0.079 / 0.069 vs 0.171; 12 episodes, so about one episode of difference).
  Note that `PLAN-robolab.md` words this result the wrong way round: a larger REPLAN_ROWS executes fewer rows per
  chunk, not more. Env-only, so cheap to try, but untested under load. Speculative.
- **Batching FLUX (`FLUX_MAX_BATCH=2`, `FLUX_BUCKETS=1,2`).** Would cut queue wait (30-270 ms per item) when two
  calls wait. It needs a second compiled bucket and more memory in a process capped at 10.5 GB, on a slice with 0.7 GB
  headroom (23,480 of 24,192 MiB). An OOM there is exactly the failure P2 guards against. Needs `resident_test` plus
  a memory reading first; the gain is at most about 0.1 s per call. Not today.
- **Lower resolution / JPEG.** Nothing to gain: FLUX input is fixed at 360x640, images already arrive at 640x360,
  router overhead outside the worker is 5 ms, transport 15-40 ms.
- **Text encoding.** The CPU text encoder runs inside the single batcher thread, so the first call of each episode
  (p50 0.53 s, p90 0.66 s, max 1.7 s) blocks the other FLUX sessions. Moving it out needs flux_action internals that I
  cannot see here. Explains part of the p99, not worth a change today.
- **Chunk blending / interpolation / faster playback.** The seam between plan and chunk is a held pose followed by a
  clamped step (0.2 rad per row limit); I found no sign in the logs that it matters. Faster playback changes grasp
  timing (the gripper needs about 1.3 s to close). No data, no local test. Speculative.
- **End of episode.** Both simulators end the episode at success (success times are far below the limits), so there
  is nothing to hold after success, and the server cannot know that the 1 s hold of MolmoSpaces has begun.
- **Stall detection / regrasp from proprioception.** The logs do not record joint states, so I cannot say how often
  FLUX stalls. A "back off towards the start pose after N unchanged chunks" rule is plausible but untested, could
  knock over partial progress in RoboLab, and should not go onto a real robot blind. Speculative.
- **Instruction rewriting.** The instruction is passed through unchanged. v9's LoRA was trained on RoboLab's own
  phrasing, so rewriting risks more than it offers. P4 will at least show the texts.
- **Routing.** Current routing is right on the data: MolmoBot-only scored 9.1 % on molmo.lab and 24 % on RoboLab.
  The one candidate is MolmoSpaces "open" (4 of 50 stage_2 episodes; MolmoBot 2 of 32 over eight runs; base FLUX 7/30
  locally). Sending "open" instructions to FLUX is worth about +0.7 episodes in expectation, needs the instruction
  text, and is untested with the v9 weights. Not worth it.

## 4. Other things that look wrong

- Docstrings in `router_server.py` and `flux_worker.py` still describe parking and 1280x720 routing; the image runs
  both-resident and sees 640x360. `flux_server.py` documents `FLUX_SEED`, which no code reads.
- `resident_test.py` never runs `RouterSession`: it calls `FluxClient.predict` and `mb._warm()` directly. A PASS says
  nothing about `_infer_flux`, so it cannot validate P1-P3 (it does validate start-up and memory).
- In MolmoSpaces lab FLUX gets the single exterior image twice (`left` and `right`). I have no evidence for a better
  choice and would leave it.
- A weak pattern, 5 runs only: molmo.lab scored 47 when FLUX latency was low (mean 0.41-0.44 s) and 29-35 when it was
  high (0.49-0.66 s, MolmoBot episodes sharing the GPU). It may be chance.

## 5. How to ship and test P1-P4 today

1. Mac (done): `python3 test_router_v10.py` -> ALL TESTS PASSED, including row-for-row parity with
   `router_server.v7.py` (the file inside the v7 and v9 images) when the v7 padding is set.
2. CLAIX, start path: `claix/router_test_v7.slurm` with
   `--bind <path>/router_server.v10.py:/opt/molmobot/router_server.py` added to the `apptainer exec` line
   (and the v9 weights bound as in job 6486526 if the base is v9). Expect `RESIDENT TEST PASS`.
3. CLAIX, end to end (the real test of the session path): `claix/robolab_eval.slurm .sim.robolab.banana_in_bowl v10`
   with the same bind in its `apptainer run` line. Check in `server.log`: `session obs:` line, `flux call` lines
   with `pad` about 7 instead of 10 at 0.31 s, success as before. About 16 min of GPU plus the queue.
4. Layer: `LAYER_FILES=<path>/router_server.v10.py=/opt/molmobot/router_server.py python3 push_layer.py <base> v10-router x <workdir>`
   (a 10 KB layer, as for v8). Base = whichever of v7-router / v9-router wins the weights comparison.
5. Board: only with the user's OK. One run cannot confirm a gain of this size, so the decision to make v10 the final
   entry rests on the mechanism and the tests, not on its score. If the final entry must be an image that has already
   scored, keep v7/v9 and skip v10.

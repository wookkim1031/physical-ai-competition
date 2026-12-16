# Team Joki — Nebius × Positronic Physical AI Competition

**Author:** [Kiwook Johan Kim](https://www.linkedin.com/in/kiwook-johan-kim-872a87304) (Team Joki is a one-person team) · Project page: https://wookkim1031.github.io/physical-ai-competition/

This is our write-up for the simulation stage of the Nebius × Positronic Physical AI Competition
(board `competition.sim_stage_2_v5`, Franka DROID arm). It explains what we submitted, how we got there, what worked
and what did not.

**Final entry:** `v9-router`, a single image that runs two policies and routes each episode to one of them.

| Group | Episodes | Score |
|---|---|---|
| MolmoSpaces, stage-2 tasks | 50 | 82.0 % |
| MolmoSpaces, lab tasks | 55 | 47.3 % |
| RoboLab, stage-2 tasks | 50 | 67.0 % |
| RoboLab, lab tasks | 55 | 54.5 % |
| **Total** (mean of the two simulators) | 210 | **about 62.1 %** |

The total is computed by us from the four group scores (MolmoSpaces 63.8 %, RoboLab 60.5 %).

## The approach in one paragraph

No single policy was good in both simulators. MolmoBot-DROID was strong on the MolmoSpaces house tasks and weak in
RoboLab (6 of 120 tasks in the organisers' check). FLUX 3 Action was the opposite. So the image holds both models in
GPU memory at once and a small router sends each episode to one of them, based on the camera image size of the first
observation. MolmoBot is our own fine-tune on planner demonstrations. FLUX is a LoRA fine-tune on scripted RoboLab
demonstrations that we generated ourselves in the public simulator.

## What is in the image

- **Router.** One server process. The first observation of a session decides the route: the MolmoSpaces house
  episodes arrive at 624x352 and go to MolmoBot; anything larger goes to FLUX. That covers RoboLab and, as the
  board logs showed, the MolmoSpaces lab episodes too (both reach the server at 640x360). Both engines stay resident on the 24 GB slice (peak about 23.5 GB in our start-path test).
- **MolmoBot-DROID, fine-tuned (`ft-pl1`).** LLM and action expert trained, vision tower and connector frozen, on
  demonstrations from the MolmoSpaces scripted planners run on the board's own episode definitions (pick,
  pick-and-place, colour and next-to tasks). Served with one camera frame and 3 flow steps to cut latency.
- **FLUX 3 Action, LoRA fine-tuned (`all1212`).** The board runs the one-step, FP8-quantised variant. We
  de-quantised it, trained LoRA adapters on the exact one-step computation that is served, merged them and
  re-quantised, so the result is a drop-in replacement for the served weights. Training data: 759 successful
  episodes (201,612 frames) from our scripted RoboLab expert; 1,200 steps on one H100.

## How we got there

Stage 1 (MolmoSpaces only, 320 episodes):

| Step | Board score |
|---|---|
| pi0.5 baseline, unchanged | 18.8 % |
| MolmoBot-DROID, our serving code | 45.3 % |
| 5 flow steps instead of 10 | about 49 % |
| 3 flow steps | 54.4 % |
| One camera frame per call | 57.7 % (mean of 4 runs) |
| Fine-tune on planner demos (`ft-pl1`) | 73.4 % |

Stage 2 (MolmoSpaces + RoboLab, then the `_v5` task set with lab tasks):

| Image | Total |
|---|---|
| `ft-pl1` alone on stage 2 | 51.3 % (MolmoSpaces 75.9, RoboLab 26.8) |
| `v7-router` (MolmoBot + stock FLUX) | 57.6 % |
| `v7-router` on the `_v5` set, three runs | 57.3 / 52.7 / 51.7 % |
| `ft-pl1` alone on the `_v5` set | 31.0 % |
| `v9-router` (MolmoBot + fine-tuned FLUX) | about 62.1 % (one run) |

## What worked

- **Latency first.** The simulator charges inference time to the episode clock, and one server handles all
  concurrent episodes. Cutting flow steps and input frames raised the score with no training at all.
- **Planner demonstrations on the board's own episodes.** This was the largest single gain (+11 to +16 points in
  stage 1).
- **Routing between two specialists** instead of training one generalist.
- **Agents for the scripted expert.** After each expert run we grouped failures by type, fixed each type separately
  and re-ran a small test before generating data in bulk. The expert went from about 24 % to 62 % on the same test
  tasks over three rounds.

## What did not work

- **Self-imitation.** Fine-tuning on the policy's own successful rollouts was worse than the base model
  (55 vs 60 of 120 locally); it copied the hesitant grasp and release behaviour of those rollouts.
- **Open/close planner demonstrations.** 69–81 % of their steps were outside the joint range the checkpoint was
  trained on, and two fine-tunes that included them regressed in every category.
- **Gripper hysteresis filter for FLUX (`v8-router`).** No gain on the board or in a paired local test.
- **MolmoBot on the lab tasks.** 9.1 % on the MolmoSpaces lab group, against 35–47 % for FLUX.
- **Lab tasks in general.** Their scenes are not public, so we could not generate demonstrations for them.

## Honest limits

- **No hard-coded behaviour, but specialised training data.** Both policies act only from the camera images, the
  robot state and the instruction. Nothing in the serving code looks at task names, scenes or episode ids, and the
  scripted experts are used only to make training data. However, the MolmoBot demonstrations were generated on the
  board's published episode definitions, and the FLUX demonstrations on copies of 11 of the RoboLab board tasks.
  Part of our gain may therefore be familiarity with those scenes, and we expect a lower score on held-out tasks.
  The router chooses a model from the camera image size, which is also specific to this board.

- **Run-to-run noise is large.** The same image scores about 3 points differently on the total from run to run,
  and 5–7 points within one group. The 62.1 % is one run; two more runs of the same image were cancelled part-way
  and were lower on the MolmoSpaces groups at that point.
- **We cannot show that task-specific demonstrations caused the RoboLab gain.** Only 11 of the 50 RoboLab stage-2
  tasks had demonstrations in the training set. On the board, those 11 tasks rose by 0.07 (mean sub-task score)
  from `v7` to `v9`, and the 39 tasks without demonstrations rose by 0.10.
- **The validation error of the FLUX fine-tune is optimistic**, because many board scenes are nearly fixed and the
  validation episodes are near-duplicates of training episodes.
- **Changes we did not submit:** a router patch that shortens the wait the router plans around each FLUX call (the
  arm idles for 17–30 % of FLUX episodes in the board logs), and a second fine-tune round with demonstrations for
  more tasks. The router patch ran one local RoboLab episode without errors and solved it; that shows it works, not
  that it scores higher.

## After the close: a photoreal fine-tune lowers the simulation score

After the board closed we tried one more MolmoBot fine-tune, `ft-dlss1`. It started from `ft-pl1` and ran 4,000 more
steps on 2×H100 (3 h 54 min). The data was the eight `ft-pl1` planner datasets plus photoreal re-renders of
MolmoSpaces episodes from the RobotDLSS dataset (part 0, shards 0–5, both appearance variants, sampling rate 2.0
each). The aim was a policy that sees images closer to real camera frames, for the real-robot finale.

We swapped only the MolmoBot checkpoint layer of `v9-router`. The FLUX path, the router and every other file stayed
identical. The image is `v12b-dlss1` (`sha256:6be4e863…355c0f`), submission `1c0fa0359dc1e7a3`, one run:

| Group | `v9-router` | `v12b-dlss1` | Change |
|---|---|---|---|
| MolmoSpaces, stage-2 tasks | 82.0 % | 70.0 % | −12.0 |
| MolmoSpaces, lab tasks | 47.3 % | 40.0 % | −7.3 |
| RoboLab, stage-2 tasks | 67.0 % | 68.4 % | +1.4 |
| RoboLab, lab tasks | 54.5 % | 52.7 % | −1.8 |
| **MolmoSpaces** | **63.8 %** | **54.3 %** | **−9.5** |
| **Total** | **62.1 %** | **about 57.2 %** | **−4.9** |

The two RoboLab groups go to FLUX, so they act as a control. They moved by 2 points or less, which is within our
run-to-run noise. The two MolmoSpaces groups are the ones the new checkpoint serves, and both fell. The fall is
larger than the 5–7 points of noise we see within one group. Our reading: photoreal frames moved the policy away
from the simulator's own rendering, and the simulation score paid for it. We could not test whether it helps on
the real robot.

Two practical lessons:

- **Check the config before you push.** Our first try (`v12-dlss1`) crashed at start-up on the board, because the
  exported `config.yaml` still held keys from a local training branch that the serving code rejects. Run
  `molmobot_finetune/fix_cfg.py` after every export. Then load the config once with the image's own loader before
  pushing.
- **Replace a layer, don't add one.** Adding a second 10 GB checkpoint on top of an image pushed it over the board's
  55 GB unpacked limit twice (`v6e`, `v11`). `serving/make_replace_layer.py` turns `push_layer.py` into a version
  that swaps one layer in place, so the unpacked size stays the same.

## Rebuild the submitted image

The final entry is `johankim1031/molmobot-droid:v9-router`,
`sha256:072b8c6893825019e34c7b9f8b64f1f4d459cc74d8ff1dcd7d972aa460156830` (submission `98445bd9d78287c`).
We built it in five steps, each on top of the last. Steps 3–5 change the image through the Docker Hub registry API
and never load it into a local Docker store, because our build machines did not have the disk space for that.

| Step | Image | How |
|---|---|---|
| 1 | `v3-f1-flow2` | `serving/Dockerfile.molmobot`: MolmoBot-DROID in bf16 (`molmobot_finetune/convert_ckpt_bf16.py`) and `serving/molmobot_server.py`, with the Qwen3 tokenizer cached for offline start. |
| 2 | `v5b-router` | `serving/Dockerfile.router`: flattens step 1 into one layer, then adds FLUX 3 Action (stock one-step FP8 variant), its Hub cache, the router and `start.sh`. |
| 3 | `v6e-router` | `serving/push_layer.py`: adds the `ft-pl1` checkpoint at `/opt/molmobot/ckpt`. Export with `molmobot_finetune/export_bf16.sh ft-pl1 10000`, then `molmobot_finetune/fix_cfg.py`. |
| 4 | `v7-router` (`sha256:ce41ce1b…62a08f`) | `serving/slim_image.py`: removes the old `model.pt` from the flattened base layer, so the image unpacks to 45.2 GB instead of 55.2 GB. |
| 5 | `v9-router` (`sha256:072b8c68…0830`) | `serving/push_layer.py` with `LAYER_FILES`: adds the FLUX `all1212` weights (`flux_finetune/train_all1212.slurm`) at `/opt/flux/weights/droid/variants/sd-fp8r/`. |

The image is public on Docker Hub, so to run our entry you can pull it by digest. You don't need to rebuild it.
Rebuilding it from scratch also needs the weights and data listed under *Notes on the code*.

## Compute

- Training and data generation: RWTH Aachen CLAIX (H100 nodes).
- Local benchmarking: one shared workstation GPU.
- Earlier data generation: a small Nebius budget.

## Data and rules

All training demonstrations were generated by us in the public simulators (MolmoSpaces planners, our scripted
RoboLab expert). We did not train on data from the organisers' evaluation runs.

## Repository layout

| Folder | What it holds |
|---|---|
| `serving/` | What runs in the submitted image: `router_server.py` (the router as shipped in `v7-router` and `v9-router`), `molmobot_server.py` (MolmoBot path, one frame, batched across sessions), `flux_worker.py` (FLUX in its own interpreter), Dockerfiles, start-path tests, `push_layer.py` (adds a weights layer to an image through the registry API), `slim_image.py` (removes a file from earlier layers) and `make_replace_layer.py` (makes a version of `push_layer.py` that replaces a layer instead of adding one). |
| `flux_finetune/` | `convert_h5.py` (expert episodes to training data), `train_sd_lora.py` (LoRA on the one-step served computation, merge and re-quantise), and the Slurm job. |
| `robolab_expert/` | The scripted RoboLab expert, version 4 (`expert_core.py`, `robolab_expert.py`), its merge notes and tests, the randomised task copies (`joki_rand/`, made by `gen_rand_tasks.py`), task lists and Slurm jobs. |
| `molmobot_finetune/` | Slurm jobs for planner data generation on CPU nodes and for the MolmoBot fine-tune on planner demonstrations; `export_bf16.sh` and `convert_ckpt_bf16.py` (training checkpoint to a servable bf16 directory) and `fix_cfg.py` (makes the exported config loadable by the serving code). |
| `unsubmitted_router_patch/` | The router patch we wrote on the last day and did not submit, with its diff, test and review notes. |
| `analysis/` | Scripts that read the board result files, and our per-task analysis of the board runs. |

Notes on the code:

- Cluster user names, project accounts and host names are replaced by placeholders (`YOUR_USER`, `YOUR_ACCOUNT`).
  The scripts keep the paths of our setup and will need editing to run elsewhere.
- `robolab_expert/robolab_expert_v4.slurm` and `flux_finetune/train_all1212.slurm` are the jobs that produced the
  final demonstrations and the final FLUX weights. The other Slurm scripts are earlier versions.
- The code depends on MolmoBot, MolmoSpaces, FLUX 3 Action, RoboLab and the Positronic harness, which are not
  included. Model weights and demonstration data are not included either.

## Licence

The code in this repository is released under the [Apache License 2.0](LICENSE). The upstream projects it builds on
(MolmoBot, MolmoSpaces, FLUX 3 Action, RoboLab, the Positronic harness) and their model weights keep their own
licences.

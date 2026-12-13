# Board analysis, competition.sim_stage_2_v5 (written 13 Dec 2026, ~01:30 UTC)

Read-only analysis. Nothing was submitted, started or changed. Raw board files are in `raw/`; `load.py`, `make_tables.py`,
`loglat.py` rebuild every number here. `fetch_results.py <dir with status JSONs> <this folder>` downloads new result files.

## 0. What is and is not in the data

- **v9 RoboLab results do not exist yet.** At 01:11 UTC all three v9 runs showed robolab.stage_2 and robolab.lab_v5 as
  "running" with 0 episodes reported (started 23:17 UTC), and run 3's molmo.lab_v5 had just started. Every v9 statement
  about RoboLab below is therefore a prediction or a rule, not a result.
- **v7 has three complete runs on v5, not two**: `4e0e75dea007a3d4` (v7a, 25 Nov, the organiser's first try; logged as
  having a platform fault, but all four groups are scored with 0 unscored episodes; its robolab.stage_2 part ran on
  29 Nov), `5e3ff3403b12094d` (v7b) and `637f15ab5786a7b2` (v7c). I use all three and flag v7a where it matters.
- Also used: v8 `12f5d61e6688d8f3` and the MolmoBot-only run `44f5cc26cd6e9df4` ("mb").
- **Total** = all 210 episodes pooled (checked against the logged v6-pl1 numbers 38.1 / 23.9 / 31.0). One episode is
  0.476 total points. robolab.stage_2 is scored by mean subtask score (partial credit); the other three groups are 0/1.
- **Failure type cannot be read from the board files.** result.json has only success, subtask score, sim time and
  limit per episode. policy.log has no task names, no actions and no gripper state, and its sessions cannot be matched
  to episodes. So "never grasped" versus "grasped but wrong place" is not determinable. What can be said:
  - No errors: 0 unscored episodes, `error` null, no error lines in any policy log.
  - **Every failed episode runs to its horizon** (sim time = limit, or limit minus 1-10 s). No failure ends early.
    Successes end early, typically in 10-25 % of the limit in the lab groups. Failures are therefore "never reached the
    goal", not "too slow by a little"; longer limits would not help.
  - Partial credit exists only in robolab.stage_2 (15-20 of ~30 failed episodes per run have a score above 0).
  - "Policy idle" is visible only in aggregate, from the router's FLUX log lines (section 3).

## 1. Scores per run

| run | image | molmo.stage_2 | molmo.lab_v5 | robolab.stage_2 | robolab.lab_v5 | Molmo | RoboLab | Total |
|---|---|---|---|---|---|---|---|---|
| v7a 4e0e75de | v7 | 76.0 | 47.3 | 58.7 | 49.1 | 61.0 | 53.7 | 57.3 |
| v7b 5e3ff340 | v7 | 74.0 | 41.8 | 55.2 | 41.8 | 57.1 | 48.2 | 52.7 |
| v7c 637f15ab | v7 | 74.0 | 34.5 | 59.0 | 41.8 | 53.3 | 50.0 | 51.7 |
| **v7 mean** | | 74.7 | 41.2 | 57.6 | 44.2 | 57.1 | 50.6 | **53.9** |
| v8 12f5d61e | v8 | 82.0 | 29.1 | 54.7 | 47.3 | 54.3 | 50.8 | 52.6 |
| v9a 98445bd9 | v9 | 82.0 | 47.3 | pending | pending | 63.8 | | |
| v9b 1239ede0 | v9 | 72.0 | 32.7 | pending | pending | 51.4 | | |
| v9c 56a79c3b | v9 | 68.0 | running | pending | pending | | | |
| mb 44f5cc26 | MolmoBot only | 70.0 | 9.1 | 24.2 | 23.6 | 38.1 | 23.9 | 31.0 |

v9 so far: molmo.stage_2 mean 74.0 (v7 74.7), molmo.lab_v5 mean 40.0 over two runs (v7 41.2). **No visible difference
from v7 on MolmoSpaces**; the RoboLab-only fine-tune did not break the MolmoSpaces lab tasks.

## 2. Noise

| group | same-image runs | scores | empirical SD | SD if episodes were independent | episodes that differ between two runs |
|---|---|---|---|---|---|
| molmo.stage_2 | v7 x3, v8, v9 x3 (MolmoBot path byte-identical) | 76 74 74 82 82 72 68 | 5.1 | 4.2 | 3-15 of 50 (median 9) |
| molmo.lab_v5 | v7 x3 | 47.3 41.8 34.5 | 6.4 | 3.5 | 3, 8, 11 of 55 |
| molmo.lab_v5 | v9 x2 | 47.3 32.7 | (range 14.6) | 4.5 | 12 of 55 |
| robolab.stage_2 | v7 x3 | 58.7 55.2 59.0 | 2.1 | 3.4 | 14-19 of 50 |
| robolab.lab_v5 | v7 x3 | 49.1 41.8 41.8 | 4.2 | 4.8 | 10-18 of 55 |
| Total | v7 x3 | 57.3 52.7 51.7 | 3.0 | 2.6 (from the group SDs) | |

- Working figures per run (1 SD): molmo.stage_2 5, molmo.lab_v5 7, robolab.stage_2 3, robolab.lab_v5 4.5, Total 3.
  These rest on 2-7 runs each, so each SD is itself uncertain by roughly a factor 1.5.
- **How big a difference is believable** (2 SE):
  - one run against one run: Total 8.5; molmo.stage_2 14; molmo.lab_v5 20; robolab.stage_2 8.5; robolab.lab_v5 13;
  - mean of 3 runs against mean of 3 runs: Total 5; molmo.lab_v5 11; robolab.stage_2 5; robolab.lab_v5 7.
- Consequence: v8 against v7 and every single-run comparison made so far are inside the noise. No image tested on v5
  differs believably from v7 in any group, except MolmoBot-only being worse on the three FLUX groups.
- **molmo.lab_v5 is noisier than independent episodes allow** (SD 6.4-10 against 3.5-4.5), so something acts on a
  whole run. The FLUX latency in the run's policy log lines up with it (section 3).

## 3. Run-level cause in molmo.lab_v5: FLUX latency

From the `router INFO flux call` lines of each run's policy log (the Nov logs are short excerpts; v7b has no log for this group):

| run | molmo.lab_v5 score | FLUX worker time, median / p90 ms | rows the arm holds still per FLUX call | wall time of the group |
|---|---|---|---|---|
| v7a | 47.3 | 309 / 710 | 7.8 (0.52 s) | 66 min |
| v9a | 47.3 | 307 / 603 | 7.3 (0.49 s) | 68 min |
| v9b | 32.7 | 416 / 798 | 8.7 (0.58 s) | 29 min |
| v7c | 34.5 | 573 / 1155 | 11.7 (0.78 s) | 25 min |
| v8 | 29.1 | 498 / 1028 | 10.5 (0.70 s) | 28 min |

- The two runs with ~308 ms FLUX calls scored 47.3; the three with 416-573 ms scored 29-35. Five runs, so this is a
  correlation, not proof (a 2-against-3 split this clean happens by chance 1 time in 10). In v7c and v8 the group ran
  at the same time as the MolmoBot episodes of molmo.stage_2 on the same GPU slice; in v9a it ran after them.
- It changes two earlier readings:
  - v8's 29.1 is not evidence that the gripper hysteresis hurts. Against v7c (same latency class) v8 is 2 tasks
    better, 5 worse.
  - v9a = v7a and v9b ~ v7c at matched latency, which supports "v9 = v7 on molmo.lab_v5".
- The RoboLab groups show no such pattern in four runs (robolab.lab_v5: 49.1 and 41.8 at low latency, 41.8 and 47.3
  with a slow tail). molmo.stage_2 (MolmoBot) shows none either (model time 190 ms gave 74 and 82; 315 ms gave 74 and 82).
- **The arm pauses in every FLUX call, by construction.** The router replans only when at most 8 plan rows are left
  (`ROUTER_FLUX_REPLAN_ROWS=8`), but pads at least ceil((1.15 x 0.3 s + 0.3 s) x 15) = 10 rows. So the "plan covers
  the latency" branch can never run: in 100 % of logged FLUX calls in every run the plan ran dry and the arm held
  still for 5-12 rows (0.4-0.8 s) out of a 35-45 row cycle, i.e. 13-26 % of the time. This is the only "policy idle"
  measure the data gives. Whether removing it raises the score is untested.

## 4. Where the points are lost (v7, mean of three runs)

| group | always solved | always failed | mixed | total points lost on always-failed | total points lost on mixed |
|---|---|---|---|---|---|
| molmo.stage_2 (50) | 29 | 6 | 15 | 2.9 | 3.2 |
| molmo.lab_v5 (55) | 17 | 27 | 11 | 12.9 | 2.5 |
| robolab.stage_2 (50) | 14 | 9 | 27 | 4.3 | 5.8 |
| robolab.lab_v5 (55) | 14 | 20 | 21 | 9.5 | 5.1 |

- 22 of the 46 total points still missing sit in lab tasks FLUX never solves. Rough split by task name (my own
  keyword grouping, approximate):

| lab task family | molmo.lab_v5: episodes, solved | robolab.lab_v5: episodes, solved | total points lost (both) |
|---|---|---|---|
| drawer (open, close, put inside) | 7, 6 % | 7, 19 % | 5.8 |
| stack / unstack / on top | 4, 0 % | 6, 22 % | 4.1 |
| into cup / glass / mug | 4, 0 % | 3, 33 % | 2.9 |
| flip / lid / open book / turn | 4, 60 % | 5, 7 % | 3.0 |
| move left/right/forward, beside | 12, 57 % | 12, 44 % | 5.7 |
| other pick and place (bowl, box, tray, table, plate) | 24, 53 % | 22, 68 % | 8.6 |

- molmo.stage_2 by family over the 7 identical-path runs: Close 93 % (4 episodes), Open 7 % (4 episodes, 1.8 total
  points lost), Pick 84 % (18), PickAndPlace 83 % (18), Color 76 % (3), NextTo 48 % (3). Five PickHard episodes
  (1011, 295, 772, 1146, 1068) flip in about half the runs and cause most of the group's noise.
- robolab.stage_2: 15 long tasks (limit 100 s or more, mostly several objects) sit at a stable partial score and lose
  3.5 total points: CondimentsInBin 0.25 in all four FLUX runs, ElectronicsInBin 0.31, FoodPacking2Boxes 0.38,
  FoodPacking2Cans 0.38, BBQSauceInBin 0.38, ToolsPickingAllHammers 0.31, UtensilsInMug 0.12. FLUX completes one
  object and then makes no further progress before the horizon.
- GrabAFruit and PutTwoMugsOnShelf show subtask score 1.0 without "success" in several runs. That costs nothing: the
  group is scored on the subtask score.

## 5. Scripted expert and v9 training data against the board

**The v5 robolab.stage_2 group has 50 tasks, and only 17 of them are in `board_robolab_40.txt`**, the list the board
demo jobs used (6440917 and 6441232-35). The other 23 tasks of that list are no longer on the board.

- Board tasks with demos in v9: **11 of 50** (BBQSauceInBin, BananasInBinOneMore, CannedFoodInBin, CondimentsInBin,
  PickOrangeObject, RedDishesInBin, RedItemsInBin, RubiksCubeBehindBowl, RubiksCubeOrBanana, UnstackRubiksCube,
  WoodSpatulaToBowl), about 12-16 near-duplicate demos each. Demo counts in the table are v2 + v3 successes from the
  job summaries; the exact count after conversion (759 episodes in all) is not in the local files.
- In the list but 0 demos (expert failed or skipped): ElectronicsInBin, KeyboardOutOfBin, ReorientRedMug,
  Stack3RubiksCube, ToolsPickingAllHammers, WhiteMugInCenterOfTable.
- **33 board tasks were never run by the expert** and were excluded from every data job by `--exclude board_all.txt`.
- **robolab.lab_v5 (55 tasks) is in no list.** `board_all.txt` is these 50 stage_2 tasks plus the 23 dropped ones, not
  "40 stage_2 + 33 lab" as the 13 Dec log entry says. v9 has no demos of any lab_v5 task, and the queued v4 jobs
  (6492585-88) will not produce any.
- What v9 can gain where it has demos: v7 loses 3.8 task-points on those 11 tasks (WoodSpatulaToBowl 1.0,
  CondimentsInBin 0.75, RedItemsInBin 0.67, BBQSauceInBin 0.67, PickOrangeObject 0.33, RubiksCubeBehindBowl 0.22,
  RedDishesInBin 0.17). **Solving all of them perfectly is +7.6 on robolab.stage_2 = +1.8 Total**, which is below what
  three runs against three can detect in the totals (5). On the other 39 tasks v7 loses 17.4 task-points (8.3 Total);
  whether the fine-tune helps or hurts there is unknown.

## 6. Top 10 opportunities, ranked by expected Total gain per hour of work

Gains are my estimates from the evidence stated; none is measured.

1. **Resubmit only if the entry that currently counts scored below its image's expected total.** The last scored
   entry counts and one run has SD ~3 Total. A redraw taken only when the current run is below the mean is worth
   about 0.4 SD = +1.2 Total in expectation; 5 minutes of work. Evidence: v7's three totals 57.3 / 52.7 / 51.7.
   Conditions: the new run must finish scoring before 23:59 UTC (6-7 Dec: 1-1.5 h; 25 Nov: 10-12 h; tonight's runs
   were past 2 h with RoboLab unfinished), and it only moves the board number, not the finalist re-run.
2. **Compare v9 and v7 on the 160 FLUX episodes only, and first on the 11 tasks with demos.** molmo.stage_2 runs the
   same MolmoBot code in both images, so its difference (so far -0.7) is pure noise of SD 1.2 Total and should be
   left out. 0 h; avoids a coin-flip choice. Rule in section 7.
3. **Route "close ... drawer" instructions to MolmoBot, whatever the image size.** RoboLab lab CloseTheDrawer and
   CloseTheTopDrawer: FLUX 0 of 8 (four runs), MolmoBot 1 of 1 each (done at 35 s and 77 s); Close is MolmoBot's best
   family (93 %). The router already receives the instruction (`obs[mb.TASK]`, read in `_choose`'s session). Expected
   +1 to +2 episodes = +0.5 to +1.0 Total; 1-2 h plus the resident test and one board slot. Limits: one MolmoBot trial
   per task; MolmoBot failed the MolmoSpaces lab close_the_top_drawer (0 of 1; FLUX 0 of 6, so nothing to lose). I
   would not extend this to cup_on_the_notebook, yellow_block_in_cup and BottleOnTopOfBook (MolmoBot 1 of 1, FLUX 0 of
   4-6): single hits among ~47 tasks FLUX never solves, keyed to exact board wording, unlikely to carry to the re-run.
4. **Cut the 23 off-board tasks from the queued v4 demo jobs and put the 39 no-demo board tasks first.** A third of
   the 6492585-88 episodes go to tasks that are not scored. 15 min of work. Only pays off if a v10 can still be
   trained and scored today (data 4 h + training 2 h 10 + push and test; Slurm estimate was 14 Dec) and only if v9
   shows a gain on its demo tasks. Ceiling 8.3 Total on those 39 tasks; a realistic share is unknown.
5. **Remove the built-in pause in the FLUX path** (`ROUTER_FLUX_REPLAN_ROWS` 8 -> about 14-16, an env variable). The
   arm stands still 13-26 % of the time in every run, and the two low-latency molmo.lab runs scored 47 against 29-35.
   If latency is causal and the change removes it, molmo.lab_v5 +7 = +1.8 Total, possibly more in RoboLab. 30 min to
   build, but it is untested, the sign is unknown, and one board run cannot confirm it (group SD 7). Not for the
   final entry tonight unless it can be run in a local sim first; first choice for the finalist stage.
6. **Multi-object stage_2 tasks stuck at partial credit** (3.5 Total lost on 15 tasks). Candidate: the planned
   sub-instruction rewrite (PLAN-robolab Track R1), or demos of the second and later objects. 3-5 h, no local
   evidence yet that FLUX follows a rewritten instruction. Four of these tasks are in v9's demo set
   (CondimentsInBin, BBQSauceInBin and the two already solved), so v9's result on them is the cheapest test.
7. **v4 expert fixes for board tasks v9 had no demos of**: Stack3RubiksCube (v7 0.67, v4 expert 4/4),
   ElectronicsInBin (v4 1/4), plus FruitsOnPlate-type tasks. At most +0.3 Total; rides on item 4 for free.
8. **molmo.stage_2 Open** (4 episodes, 2 successes in 28 runs, 1.8 Total) and **NextTo** (0.7 Total). Known weak
   MolmoBot skills; earlier fine-tunes did not fix them. Days, not hours.
9. **Lab skills FLUX never shows** (drawers, stacking, into cup/glass, flipping, lids): 22 Total, the largest pool.
   No public lab tasks and no articulated RoboLab assets; needs new data (MolmoSpaces planner). Days.
10. **Do not spend a slot on v8's hysteresis or on MolmoBot for lab scenes.** v8 = v7 within noise in all groups;
    MolmoBot-only scores 9 % on molmo.lab_v5 and 24 % on both RoboLab groups. 0 h, avoids a loss.

## 7. Decision rule for tonight (v9 x3 against v7 x3)

Use the three v7 runs. Leave molmo.stage_2 out. Let
`D = [ (sum of robolab.stage_2 subtask scores + robolab.lab_v5 successes + molmo.lab_v5 successes) of v9, mean over its runs ] - [ same for v7 = 75.8 ]`,
in episodes out of 160 (v7 parts: 28.8 + 24.3 + 22.7; v9's molmo.lab part so far is 22.0 over two runs). One episode
= 0.48 Total. The SE of D with 3 runs each is about 4 episodes (1.9 Total).

1. **D >= +2 episodes (+1 Total): final = v9.**
2. **D <= -2 episodes: final = v7.**
3. **Between -2 and +2** the totals cannot separate them. Look at the 7 demo tasks that are not saturated
   (WoodSpatulaToBowl, CondimentsInBin, RedItemsInBin, BBQSauceInBin, PickOrangeObject, RubiksCubeBehindBowl,
   RedDishesInBin; v7 mean sum 3.2 of 7, v8 2.4):
   - v9 mean sum >= 4.7 (+1.5) and the other 39 stage_2 tasks not down by more than 1.5 task-points: **v9** (the
     fine-tune does what it was built for);
   - otherwise **v7** (three complete runs, no known weakness, and the finalist re-run uses unpublished tasks where
     board-task demos help least).
4. A swing of molmo.lab_v5 alone is not a reason: check the FLUX worker median in that run's log first (about 310 ms
   or 420-570 ms) and compare only runs of the same class.
5. Fewer than two v9 runs with both RoboLab groups scored by 12:00 UTC: final = v7.

Then, for the chosen image (opportunity 1):
- v9 chosen: find out which of the three v9 runs the board treats as the last scored one. If its Total is at or above
  the v9 mean, submit nothing more. If below, resubmit v9 once, early enough to be scored.
- v7 chosen: v7 must be resubmitted anyway (the v9 runs are later). Expected Total 53.9, SD 3.
- Submit the final entry by about 12:00 UTC and nothing after it. A run that fails or is still unscored at 23:59 UTC
  leaves the previous scored entry in place, which would be a v9 run.

## 8. Per-task tables

Columns: v7a/b/c, v8, v9a/b/c (n/a = not scored yet), mb = MolmoBot only. Lab groups and molmo.stage_2: 1 = success.
robolab.stage_2: mean subtask score (the scored quantity); "(ns)" = score 1.0 but success flag not set. Sorted by v7
mean, worst first. "always fails" = 0 in every FLUX/router run listed.

### molmo.stage_2 (50 episodes, 1 trial each)

| task | limit s | v7a | v7b | v7c | v8 | v9a | v9b | v9c | mb | FLUX mean (v7x3) | class |
|---|---|---|---|---|---|---|---|---|---|---|---|
| holodeck/OpenHard/1621 | 32 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | always fails |
| holodeck/PickandPlaceHard/927 | 41 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0.00 | flaky |
| ithor/OpenDG/211 | 32 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | always fails |
| ithor/OpenDG/422 | 32 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0.00 | flaky |
| procthor/OpenHard/1544 | 32 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0.00 | flaky |
| procthor/PickandPlaceColorHard/896 | 41 | 0 | 0 | 0 | 1 | 1 | 1 | 0 | 0 | 0.00 | flaky |
| holodeck/PickHard/295 | 21 | 0 | 0 | 1 | 1 | 0 | 1 | 0 | 0 | 0.33 | flaky |
| holodeck/PickHard/772 | 21 | 1 | 0 | 0 | 1 | 1 | 1 | 0 | 1 | 0.33 | flaky |
| procthor/PickandPlaceDroidMiniBench/912 | 47 | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 1 | 0.33 | flaky |
| procthor/PickandPlaceHard/1235 | 41 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0.33 | flaky |
| procthor/PickandPlaceNextToHard/319 | 32 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0.33 | flaky |
| holodeck/PickHard/1011 | 21 | 1 | 0 | 1 | 1 | 1 | 0 | 0 | 0 | 0.67 | flaky |
| ithor/CloseHard/628 | 32 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 0.67 | flaky |
| procthor/PickHard/1146 | 21 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0.67 | flaky |
| procthor/PickandPlaceDroidMiniBench/280 | 47 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0.67 | flaky |
| procthor/PickandPlaceDroidMiniBench/595 | 47 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 0 | 0.67 | flaky |
| procthor/PickandPlaceDroidMiniBench/788 | 47 | 1 | 1 | 0 | 1 | 0 | 1 | 1 | 1 | 0.67 | flaky |
| procthor/PickHard/1054 | 21 | 0 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0.67 | flaky |
| procthor/PickHard/1068 | 21 | 1 | 0 | 1 | 1 | 1 | 0 | 0 | 0 | 0.67 | flaky |
| procthor/PickandPlaceColorHard/79 | 41 | 1 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | 0.67 | flaky |
| procthor/PickandPlaceNextToHard/745 | 32 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0.67 | flaky |
| holodeck/CloseHard/115 | 32 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| holodeck/PickHard/1133 | 21 | 1 | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 1.00 | flaky |
| holodeck/PickandPlaceHard/0 | 41 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| ithor/CloseDG/445 | 32 | 1 | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 1.00 | flaky |
| ithor/CloseDG/862 | 32 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickDroidMiniBench/173 | 32 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickDroidMiniBench/276 | 32 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickDroidMiniBench/561 | 32 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickDroidMiniBench/574 | 32 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickDroidMiniBench/592 | 32 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickDroidMiniBench/895 | 32 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickDroidMiniBench/909 | 32 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickDroidMiniBench/971 | 32 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickDroidMiniBench/985 | 32 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 1.00 | always solved |
| procthor/PickHard/1433 | 21 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickandPlaceDroidMiniBench/328 | 47 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | 1 | 1.00 | flaky |
| procthor/PickandPlaceDroidMiniBench/365 | 47 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickandPlaceDroidMiniBench/525 | 47 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickandPlaceDroidMiniBench/561 | 47 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickandPlaceDroidMiniBench/696 | 47 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickandPlaceHard/1648 | 41 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickandPlaceHard/659 | 41 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickandPlaceHard/789 | 41 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickHard/1665 | 21 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickandPlaceHard/1557 | 41 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickandPlaceHard/1697 | 41 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickandPlaceHard/951 | 41 | 1 | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 1.00 | flaky |
| procthor/PickandPlaceColorHard/17 | 41 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| procthor/PickandPlaceNextToHard/29 | 32 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.00 | always solved |
| **group score %** | | **76.0** | **74.0** | **74.0** | **82.0** | **82.0** | **72.0** | **68.0** | **70.0** | | |

### molmo.lab_v5 (55 episodes, 1 trial each)

| task | limit s | v7a | v7b | v7c | v8 | v9a | v9b | v9c | mb | FLUX mean (v7x3) | class |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blocks_in_the_bowl | 241 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| bottle_from_box_to_table | 241 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| bottle_on_top_of_book | 241 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| close_the_top_drawer | 241 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| cube_in_drawer_close | 241 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| cube_out_of_the_basket | 241 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| cup_on_the_notebook | 200 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 1 | 0.00 | always fails (FLUX/all runs) |
| flip_the_cup_over | 241 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| fork_inside_open_drawer | 160 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| knife_in_the_cup | 241 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| knife_in_the_drawer | 230 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| move_mug_left | 140 | 0 | 0 | 0 | 0 | 1 | 0 | n/a | 0 | 0.00 | flaky |
| move_spoon_right | 241 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| move_toy_left | 241 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| orange_block_on_green_block | 241 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| pen_from_cup_to_book | 241 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| pen_in_the_bowl | 180 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| place_mug_on_table | 230 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| put_cube_in_bowl | 140 | 0 | 0 | 0 | 0 | 1 | 1 | n/a | 0 | 0.00 | flaky |
| screwdriver_in_drawer_close | 241 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| sponge_out_of_the_drawer | 241 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| spoon_in_cup_then_table | 241 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| stack_the_cups | 241 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| toy_onto_the_plate | 200 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| unstack_the_boxes | 241 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| yellow_block_in_blue_cup | 241 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| yellow_block_in_cup | 241 | 0 | 0 | 0 | 0 | 0 | 0 | n/a | 1 | 0.00 | always fails (FLUX/all runs) |
| cup_in_the_drawer | 200 | 0 | 0 | 1 | 1 | 1 | 0 | n/a | 0 | 0.33 | flaky |
| marker_beside_the_mug | 150 | 1 | 0 | 0 | 0 | 1 | 0 | n/a | 0 | 0.33 | flaky |
| move_spoon_left | 241 | 1 | 0 | 0 | 1 | 0 | 1 | n/a | 0 | 0.33 | flaky |
| pen_out_of_the_glass | 241 | 1 | 0 | 0 | 0 | 0 | 0 | n/a | 0 | 0.33 | flaky |
| place_cube_on_table | 200 | 0 | 0 | 1 | 0 | 1 | 1 | n/a | 0 | 0.33 | flaky |
| blocks_out_of_bowl | 241 | 1 | 1 | 0 | 0 | 1 | 1 | n/a | 0 | 0.67 | flaky |
| lid_off_the_pan | 241 | 1 | 1 | 0 | 0 | 0 | 0 | n/a | 0 | 0.67 | flaky |
| marker_out_of_the_mug | 220 | 1 | 1 | 0 | 1 | 1 | 0 | n/a | 0 | 0.67 | flaky |
| move_marker_left | 230 | 1 | 1 | 0 | 0 | 1 | 0 | n/a | 0 | 0.67 | flaky |
| move_pan_left | 241 | 1 | 1 | 0 | 0 | 1 | 0 | n/a | 0 | 0.67 | flaky |
| screwdriver_from_cup_to_table | 230 | 1 | 1 | 0 | 0 | 1 | 1 | n/a | 0 | 0.67 | flaky |
| banana_in_the_basket | 241 | 1 | 1 | 1 | 0 | 1 | 1 | n/a | 1 | 1.00 | flaky |
| banana_onto_table | 220 | 1 | 1 | 1 | 1 | 1 | 1 | n/a | 0 | 1.00 | always solved |
| banana_out_of_bowl | 220 | 1 | 1 | 1 | 1 | 1 | 1 | n/a | 0 | 1.00 | always solved |
| blue_cup_on_the_tray | 241 | 1 | 1 | 1 | 1 | 1 | 1 | n/a | 0 | 1.00 | always solved |
| bottle_on_the_tray | 241 | 1 | 1 | 1 | 1 | 1 | 0 | n/a | 1 | 1.00 | flaky |
| cube_from_box_to_table | 241 | 1 | 1 | 1 | 1 | 1 | 1 | n/a | 0 | 1.00 | always solved |
| cube_out_of_the_bowl | 120 | 1 | 1 | 1 | 1 | 1 | 1 | n/a | 0 | 1.00 | always solved |
| cup_out_of_the_box | 241 | 1 | 1 | 1 | 1 | 1 | 1 | n/a | 0 | 1.00 | always solved |
| flip_over_the_plate | 241 | 1 | 1 | 1 | 0 | 1 | 1 | n/a | 0 | 1.00 | flaky |
| marker_in_bowl | 230 | 1 | 1 | 1 | 0 | 1 | 0 | n/a | 0 | 1.00 | flaky |
| marker_to_right_of_table | 241 | 1 | 1 | 1 | 1 | 1 | 0 | n/a | 0 | 1.00 | flaky |
| move_basket_right | 241 | 1 | 1 | 1 | 0 | 1 | 1 | n/a | 0 | 1.00 | flaky |
| move_bowl_right | 241 | 1 | 1 | 1 | 1 | 1 | 1 | n/a | 0 | 1.00 | always solved |
| move_box_left | 241 | 1 | 1 | 1 | 1 | 1 | 0 | n/a | 1 | 1.00 | flaky |
| move_mug_right | 230 | 1 | 1 | 1 | 1 | 1 | 1 | n/a | 0 | 1.00 | always solved |
| mug_out_of_the_box | 241 | 1 | 1 | 1 | 1 | 0 | 1 | n/a | 0 | 1.00 | flaky |
| turn_the_marker_right | 230 | 1 | 1 | 1 | 1 | 1 | 1 | n/a | 0 | 1.00 | always solved |
| **group score %** | | **47.3** | **41.8** | **34.5** | **29.1** | **47.3** | **32.7** | pending | **9.1** | | |

### robolab.stage_2 (50 episodes, 1 trial each)

| task | limit s | v7a | v7b | v7c | v8 | v9a | v9b | v9c | mb | FLUX mean (v7x3) | class | expert v2 (x/4) | expert v3 (x/12) | expert v4 fixtest | v9 demos (approx) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KeyboardOutOfBin | 70 | 0.00 | 0.00 | 0.00 | 1.00 | n/a | n/a | n/a | 0.00 | 0.00 | flaky | 0/4 | 0/12 | - | 0 |
| MarkerInMug | 50 | 0.00 | 0.00 | 0.00 | 0.00 | n/a | n/a | n/a | 0.00 | 0.00 | always fails (FLUX/all runs) | not run | not run | - | 0 |
| MouseOnKeyboard | 70 | 0.00 | 0.00 | 0.00 | 0.00 | n/a | n/a | n/a | 0.00 | 0.00 | always fails (FLUX/all runs) | not run | not run | - | 0 |
| PhoneOrRemoteInBin | 70 | 0.00 | 0.00 | 0.00 | 0.00 | n/a | n/a | n/a | 0.00 | 0.00 | always fails (FLUX/all runs) | not run | not run | - | 0 |
| RecycleCarton | 100 | 0.00 | 0.00 | 0.00 | 0.00 | n/a | n/a | n/a | 0.00 | 0.00 | always fails (FLUX/all runs) | not run | not run | - | 0 |
| SpoonInMug | 70 | 0.00 | 0.00 | 0.00 | 0.00 | n/a | n/a | n/a | 0.00 | 0.00 | always fails (FLUX/all runs) | not run | not run | - | 0 |
| ThrowAwaySnacks | 130 | 0.00 | 0.00 | 0.00 | 0.00 | n/a | n/a | n/a | 0.00 | 0.00 | always fails (FLUX/all runs) | not run | not run | - | 0 |
| WoodSpatulaToBowl | 70 | 0.00 | 0.00 | 0.00 | 0.00 | n/a | n/a | n/a | 0.00 | 0.00 | always fails (FLUX/all runs) | 3/4 | 12/12 | - | 15 |
| YellowAndWhiteObjectsInBin | 70 | 0.00 | 0.00 | 0.00 | 0.50 | n/a | n/a | n/a | 0.00 | 0.00 | flaky | not run | not run | - | 0 |
| ReorientJug | 70 | 0.00 | 0.50 | 0.00 | 0.00 | n/a | n/a | n/a | 0.50 | 0.17 | flaky | not run | not run | - | 0 |
| UtensilsInMug | 100 | 0.00 | 0.00 | 0.50 | 0.00 | n/a | n/a | n/a | 0.00 | 0.17 | flaky | not run | not run | - | 0 |
| CondimentsInBin | 190 | 0.25 | 0.25 | 0.25 | 0.25 | n/a | n/a | n/a | 0.00 | 0.25 | partial, stable | 4/4 | 12/12 | - | 16 |
| ToolsPickingAllHammers | 250 | 0.25 | 0.00 | 0.50 | 0.50 | n/a | n/a | n/a | 0.00 | 0.25 | flaky | 0/4 | not run (timeout) | 0/4 | 0 |
| BBQSauceInBin | 100 | 0.50 | 0.00 | 0.50 | 0.50 | n/a | n/a | n/a | 0.00 | 0.33 | flaky | 4/4 | 12/12 | - | 16 |
| BananaThenRubiksCube | 70 | 0.00 | 1.00 | 0.00 | 0.50 | n/a | n/a | n/a | 0.50 | 0.33 | flaky | not run | not run | - | 0 |
| ElectronicsInBin | 190 | 0.50 | 0.25 | 0.25 | 0.25 | n/a | n/a | n/a | 0.25 | 0.33 | flaky | 0/0 skip | 0/0 skip | 1/4 | 0 |
| FoodPacking2Boxes | 190 | 0.00 | 0.50 | 0.50 | 0.50 | n/a | n/a | n/a | 0.00 | 0.33 | flaky | not run | not run | - | 0 |
| FruitsMovingOrangeOrLime | 70 | 0.00 | 0.00 | 1.00 | 0.00 | n/a | n/a | n/a | 0.00 | 0.33 | flaky | not run | not run | - | 0 |
| RedItemsInBin | 70 | 0.50 | 0.50 | 0.00 | 0.50 | n/a | n/a | n/a | 0.00 | 0.33 | flaky | 4/4 | 12/12 | - | 16 |
| BlockStackingOrderAgnostic | 100 | 0.33 | 0.00 | 1.00 | 0.66 | n/a | n/a | n/a | 0.00 | 0.44 | flaky | not run | not run | - | 0 |
| FoodPacking3Cans | 250 | 0.67 | 0.67 | 0.00 | 0.67 | n/a | n/a | n/a | 0.00 | 0.44 | flaky | not run | not run | - | 0 |
| FoodPacking2Cans | 190 | 0.50 | 0.50 | 0.50 | 0.00 | n/a | n/a | n/a | 0.00 | 0.50 | flaky | not run | not run | - | 0 |
| BananaOnPlate | 50 | 1.00 | 0.00 | 1.00 | 1.00 | n/a | n/a | n/a | 0.00 | 0.67 | flaky | not run | not run | - | 0 |
| FruitsGreenLimesOnPlate | 100 | 0.50 | 1.00 | 0.50 | 0.50 | n/a | n/a | n/a | 0.00 | 0.67 | flaky | not run | not run | - | 0 |
| MoveBananaToBagelPlate | 100 | 0.50 | 1.00 | 0.50 | 0.50 | n/a | n/a | n/a | 0.00 | 0.67 | flaky | not run | not run | - | 0 |
| PickOrangeObject | 70 | 1.00 | 0.50 | 0.50 | 0.50 | n/a | n/a | n/a | 0.00 | 0.67 | flaky | 4/4 | 12/12 | - | 16 |
| Stack3RubiksCube | 70 | 1.00 | 0.50 | 0.50 | 0.50 | n/a | n/a | n/a | 0.00 | 0.67 | flaky | 0/4 | 0/12 | 4/4 | 0 |
| ToyInBin | 70 | 1.00 | 0.00 | 1.00 | 0.00 | n/a | n/a | n/a | 0.00 | 0.67 | flaky | not run | not run | - | 0 |
| RubiksCubeInFrontOfBowl | 40 | 0.67 | 0.67 | 0.67 | 0.67 | n/a | n/a | n/a | 0.33 | 0.67 | partial, stable | not run | not run | - | 0 |
| RubiksCubeBehindBowl | 40 | 0.67 | 1.00 | 0.67 | 0.67 | n/a | n/a | n/a | 0.33 | 0.78 | flaky | 0/0 skip | 12/12 | - | 12 |
| PutTwoMugsOnShelf | 190 | 1.00(ns) | 1.00(ns) | 0.50 | 0.00 | n/a | n/a | n/a | 0.00 | 0.83 | flaky | not run | not run | - | 0 |
| RedDishesInBin | 70 | 1.00 | 0.50 | 1.00 | 0.00 | n/a | n/a | n/a | 0.50 | 0.83 | flaky | 4/4 | 12/12 | - | 16 |
| ReorientRedMug | 70 | 1.00 | 0.50 | 1.00 | 1.00 | n/a | n/a | n/a | 1.00 | 0.83 | flaky | 0/0 skip | 0/0 skip | - | 0 |
| CubesAndBlocksInBin | 250 | 0.88 | 0.75 | 1.00 | 0.88 | n/a | n/a | n/a | 0.17 | 0.88 | flaky | not run | not run | - | 0 |
| FruitsOnPlate3 | 210 | 0.67 | 1.00 | 1.00 | 1.00 | n/a | n/a | n/a | 0.33 | 0.89 | flaky | not run | not run | - | 0 |
| PlasticBottlesInSquarePail | 190 | 1.00 | 1.00 | 0.67 | 0.67 | n/a | n/a | n/a | 0.00 | 0.89 | flaky | not run | not run | - | 0 |
| BananasInBinOneMore | 70 | 1.00 | 1.00 | 1.00 | 1.00 | n/a | n/a | n/a | 1.00 | 1.00 | always solved | 4/4 | 12/12 | - | 16 |
| BowlInBin | 70 | 1.00 | 1.00 | 1.00 | 1.00 | n/a | n/a | n/a | 0.00 | 1.00 | always solved | not run | not run | - | 0 |
| BowlStackingLeftOnRight | 30 | 1.00 | 1.00 | 1.00 | 1.00 | n/a | n/a | n/a | 0.00 | 1.00 | always solved | not run | not run | - | 0 |
| CannedFoodInBin | 70 | 1.00 | 1.00 | 1.00 | 1.00 | n/a | n/a | n/a | 1.00 | 1.00 | always solved | 4/4 | 12/12 | - | 16 |
| GrabAFruit | 40 | 1.00(ns) | 1.00(ns) | 1.00 | 1.00(ns) | n/a | n/a | n/a | 1.00 | 1.00 | always solved | not run | not run | - | 0 |
| OneBottleInSquarePail | 70 | 1.00 | 1.00 | 1.00 | 1.00 | n/a | n/a | n/a | 0.00 | 1.00 | always solved | not run | not run | - | 0 |
| RubiksCubeLeftOfBowl | 40 | 1.00 | 1.00 | 1.00 | 0.67 | n/a | n/a | n/a | 0.33 | 1.00 | flaky | not run | not run | - | 0 |
| RubiksCubeOrBanana | 40 | 1.00 | 1.00 | 1.00 | 1.00 | n/a | n/a | n/a | 1.00 | 1.00 | always solved | 4/4 | 12/12 | - | 16 |
| RubiksCube | 50 | 1.00 | 1.00 | 1.00 | 1.00 | n/a | n/a | n/a | 1.00 | 1.00 | always solved | not run | not run | - | 0 |
| RubiksCubeThenBanana | 70 | 1.00 | 1.00 | 1.00 | 1.00 | n/a | n/a | n/a | 0.50 | 1.00 | always solved | not run | not run | - | 0 |
| SauceBottlesCrate | 50 | 1.00 | 1.00 | 1.00 | 1.00 | n/a | n/a | n/a | 1.00 | 1.00 | always solved | not run | not run | - | 0 |
| StackYellowOnRed | 70 | 1.00 | 1.00 | 1.00 | 1.00 | n/a | n/a | n/a | 0.00 | 1.00 | always solved | not run | not run | - | 0 |
| UnstackRubiksCube | 100 | 1.00 | 1.00 | 1.00 | 1.00 | n/a | n/a | n/a | 1.00 | 1.00 | always solved | 4/4 | 12/12 | - | 16 |
| WhiteMugInCenterOfTable | 40 | 1.00 | 1.00 | 1.00 | 1.00 | n/a | n/a | n/a | 0.33 | 1.00 | always solved | 0/0 skip | 0/12 | 4/4 | 0 |
| **group score %** | | **58.7** | **55.2** | **59.0** | **54.7** | pending | pending | pending | **24.2** | | | | | | |

### robolab.lab_v5 (55 episodes, 1 trial each)

| task | limit s | v7a | v7b | v7c | v8 | v9a | v9b | v9c | mb | FLUX mean (v7x3) | class |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BlocksOutOfBowl | 250 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| BookFromBoxToTable | 170 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| BottleIntoTheDrawer | 250 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| BottleOnTopOfBook | 60 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 1 | 0.00 | always fails (FLUX/all runs) |
| CloseTheDrawer | 250 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 1 | 0.00 | always fails (FLUX/all runs) |
| CloseTheTopDrawer | 250 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 1 | 0.00 | always fails (FLUX/all runs) |
| CubeInDrawerClose | 250 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| FlipOverThePlate | 250 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| FlipTheCupOver | 250 | 0 | 0 | 0 | 1 | n/a | n/a | n/a | 0 | 0.00 | flaky |
| LegoInDrawerThenClose | 120 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| LidOffTheBox | 120 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| MoveBlueCupForward | 180 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| MoveMarkerForward | 250 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| MoveYellowBlockForward | 250 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| OpenTheBook | 250 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| PenInTheMug | 170 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| SpoonOffThePlate | 70 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| StackCupsInTheBowl | 250 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| UnstackTheBoxes | 250 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| UnstackTheCups | 150 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 0 | 0.00 | always fails (FLUX/all runs) |
| BottleFromBowlToTable | 150 | 1 | 0 | 0 | 1 | n/a | n/a | n/a | 0 | 0.33 | flaky |
| BottleOntoTable | 230 | 1 | 0 | 0 | 1 | n/a | n/a | n/a | 0 | 0.33 | flaky |
| LemonFromBowlToTable | 60 | 0 | 1 | 0 | 0 | n/a | n/a | n/a | 0 | 0.33 | flaky |
| LidOffThePan | 180 | 1 | 0 | 0 | 0 | n/a | n/a | n/a | 0 | 0.33 | flaky |
| MarkerInTheGlass | 120 | 1 | 0 | 0 | 0 | n/a | n/a | n/a | 0 | 0.33 | flaky |
| MoveCupRightAddMarker | 160 | 0 | 0 | 1 | 0 | n/a | n/a | n/a | 0 | 0.33 | flaky |
| MovePenLeft | 170 | 1 | 0 | 0 | 1 | n/a | n/a | n/a | 0 | 0.33 | flaky |
| MovePenRight | 170 | 1 | 0 | 0 | 1 | n/a | n/a | n/a | 0 | 0.33 | flaky |
| OrangeBlockOnGreenBlock | 250 | 1 | 0 | 0 | 0 | n/a | n/a | n/a | 0 | 0.33 | flaky |
| PenOutThenMoveCup | 250 | 0 | 1 | 0 | 0 | n/a | n/a | n/a | 0 | 0.33 | flaky |
| PickPenOntoTable | 220 | 0 | 1 | 0 | 0 | n/a | n/a | n/a | 0 | 0.33 | flaky |
| BlockFromBoxToTable | 60 | 1 | 1 | 0 | 1 | n/a | n/a | n/a | 0 | 0.67 | flaky |
| ForkInsideOpenDrawer | 160 | 0 | 1 | 1 | 1 | n/a | n/a | n/a | 0 | 0.67 | flaky |
| GreenBlockOntoTheTray | 250 | 0 | 1 | 1 | 0 | n/a | n/a | n/a | 1 | 0.67 | flaky |
| MarkerFromGlassToTable | 110 | 1 | 0 | 1 | 1 | n/a | n/a | n/a | 0 | 0.67 | flaky |
| MarkerInsideTheDrawer | 140 | 1 | 0 | 1 | 0 | n/a | n/a | n/a | 1 | 0.67 | flaky |
| MoveBoxLeft | 180 | 1 | 0 | 1 | 1 | n/a | n/a | n/a | 0 | 0.67 | flaky |
| MoveMugLeft | 120 | 0 | 1 | 1 | 1 | n/a | n/a | n/a | 0 | 0.67 | flaky |
| MoveSpoonRight | 220 | 1 | 1 | 0 | 1 | n/a | n/a | n/a | 0 | 0.67 | flaky |
| PlaceCubeOnTable | 220 | 0 | 1 | 1 | 1 | n/a | n/a | n/a | 0 | 0.67 | flaky |
| YellowBlockInBlueCup | 250 | 1 | 0 | 1 | 1 | n/a | n/a | n/a | 0 | 0.67 | flaky |
| BlockInTheBox | 190 | 1 | 1 | 1 | 1 | n/a | n/a | n/a | 1 | 1.00 | always solved |
| CubeOutOfTheBowl | 120 | 1 | 1 | 1 | 1 | n/a | n/a | n/a | 0 | 1.00 | always solved |
| CupToLeftOfTable | 130 | 1 | 1 | 1 | 1 | n/a | n/a | n/a | 0 | 1.00 | always solved |
| GreenBlockInBowl | 110 | 1 | 1 | 1 | 0 | n/a | n/a | n/a | 1 | 1.00 | flaky |
| MarkerOnTheTray | 180 | 1 | 1 | 1 | 1 | n/a | n/a | n/a | 1 | 1.00 | always solved |
| MarkerOutOfBox | 140 | 1 | 1 | 1 | 1 | n/a | n/a | n/a | 0 | 1.00 | always solved |
| MovePanLeft | 140 | 1 | 1 | 1 | 1 | n/a | n/a | n/a | 0 | 1.00 | always solved |
| MugOnThePlate | 60 | 1 | 1 | 1 | 1 | n/a | n/a | n/a | 1 | 1.00 | always solved |
| PenOutOfBowl | 170 | 1 | 1 | 1 | 1 | n/a | n/a | n/a | 0 | 1.00 | always solved |
| PickCupOntoPlate | 150 | 1 | 1 | 1 | 1 | n/a | n/a | n/a | 1 | 1.00 | always solved |
| PutCubeInBowl | 60 | 1 | 1 | 1 | 1 | n/a | n/a | n/a | 1 | 1.00 | always solved |
| ScrewdriverOnTable | 200 | 1 | 1 | 1 | 1 | n/a | n/a | n/a | 0 | 1.00 | always solved |
| ScrewdriverOnTheTray | 140 | 1 | 1 | 1 | 1 | n/a | n/a | n/a | 1 | 1.00 | always solved |
| ToyOntoThePlate | 60 | 1 | 1 | 1 | 1 | n/a | n/a | n/a | 1 | 1.00 | always solved |
| **group score %** | | **49.1** | **41.8** | **41.8** | **47.3** | pending | pending | pending | **23.6** | | |

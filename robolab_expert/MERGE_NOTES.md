# expert_code_v4: merge of the three fix2 branches

Base: `expert_code_v3`. Merged: `fix2_reset`, `fix2_stack`, `fix2_tools`. The branch notes are copied unchanged to
`notes/fix2_<name>.md`; their line numbers refer to the branch files, not to v4. v3's own notes (`notes/*.md`) and
v3's tests are kept. v3 has no `*.txt` task lists locally, so none were copied.

Nothing here ran in Isaac Sim. The checks are offline only (see "Verification").

## How the files were built
- **Both files**: a 3-way merge per file with v3 as the base (`git merge-file`), first `fix2_reset` + `fix2_stack`,
  then `fix2_tools`. Then the conflicts were resolved by hand and the clean merges were read through.
- **expert_core.py**: two textual conflicts, both additive.
  - `Config`: the three branch blocks (reset, stack, tools) are all kept, in that order, each with its comments.
  - `SlotExpert.__init__`: reset's `pre_done` and stack's `stack_objs` are both kept.
  - `run()` merged cleanly. Reset's `pre_done` filter and stack's `stack_resolve` sit side by side (see "run()").
  - Follow-up edits: `episode_label()` gained the `by_term` argument (see "Labels"), and `place()`'s docstring now
    says where deep_insert sits.
- **robolab_expert.py**: two textual conflicts, both in the episode labelling at the end of `run_task`. Reset's
  `by_term` and tools' `episode_label` / trivial save path are combined (see "Labels").
  - Everything else merged cleanly: reset's `table_centers`, `state_of(..., table_center)`, the `RESET SPLIT`
    preflight and `ex.pre_done`, and tools' argparse options, `TRUST_TERM`, `last_phase` and `term_fn`.
  - The HDF5 `expert` attr is now **`robolab_expert v0.4`**. Tools had `v0.3-fix2_tools`.
  - The `EPISODE` console line now also prints `label`.

## Conflict decisions

### Config
- Config is v3's 117 fields plus 18 new ones, with no duplicate names. `tests/t_v4.py` checks this.
- **fix2_reset**: `reset_partial`, `table_center_goal`, `center_tol`.
- **fix2_stack**: `stack_tower`, `stack_z_tol`, `stack_xy_frac`, `slip_slow`, `slip_slow_dz`.
- **fix2_tools**: `finger_clear` (+ `finger_clear_min_h`, `_pts`, `_shift`), `deep_insert` (+ `insert_min_depth`,
  `insert_max_w`, `insert_gap`, `insert_hand_clear`), `tool_com_max`.
- `Goal` gets stack's `stack` field. A 'center' goal (reset) uses the existing `pred` and needs no new field.
- `State` gets reset's `table_center`.

### Preflight in robolab_expert (order per slot)
1. v3 preflight: hold the reset step and wait up to `--reset-wait` for a slot whose goal holds at reset.
2. `plan_from_subtasks(..., table_center=cfg.table_center_goal)`. Stack's `Goal.stack` is always filled; it is only
   read with `stack_tower`.
3. `table_centers(env)`, only when the plan has a 'center' goal.
4. reset_partial split (`ec.reset_split`) for slots that would be skipped. Stack, centre, rel and lift goals cannot
   be judged, so those slots keep v3's skip. `t_v4.py` checks the stack and centre cases.
5. `SlotExpert(...)`, `ex.pre_done = ...`, `run()`.

### run() ordering within a stage
1. **pre_done** (reset): the satisfied goals are taken out of the stage, counted toward `need` and added to
   `goals_done`, so place_multi's `pending` ignores them.
2. `order()` the remaining goals by distance.
3. For each goal, **stack_resolve** (stack) runs before `attempt()`, in the main pass and in each revisit:
   - **chain already in one tower:** counted as done, nothing is picked;
   - **otherwise:** the goal is rewritten to "next chain object onto the tower top".
   In the revisit, the v3 "counted meanwhile" check comes first.
4. `attempt()`, which is v3's. A 'center' goal dispatches to `to_center()` (reset).

pre_done and stack never meet. A stacked chain cannot be judged at reset, so that slot is skipped as in v3.

### pick(): where the new grasp rules sit (v3 order otherwise unchanged)
- **tool_com_max** (tools) acts inside `tool_grasp()` (v3 priority 1). It keeps only candidates within 1.5 cm of the
  COM and cycles through them. If none are that close, it uses v3's list.
- **finger_clear** (tools) runs after v3's `shelf_clear_grasp`. It applies only to `generic`/`neck` grasps of
  objects at least 0.15 m tall, and never to rim grasps. Like the shelf-clear rule, it never moves tool, stalk,
  chord, slab or cap grasps. Under a shelf both rules can apply: shelf-clear first, then finger_clear on its result.
- **slip_slow** (stack) runs after the normal lift, not after the under-shelf lift. If the object slid more than
  8 mm in the pads, the grasp counts as slow (`held_slow`), so `carry_speed` drops to 0.10. That is the same minimum
  as the slow kinds and shelf goals, and below tools' 0.15. The tool slip check still follows.

### place() / goal precedence (v4)
| goal | path |
|---|---|
| `center` (reset: object_on_center / object_center_of with the table as reference) | `to_center()`, never `place()`. No shelf, open-side, multi or insert logic applies. If the table centre is unknown, it falls back to v3's `to_table`. |
| order-agnostic `stacked` (stack) | resolved to "object onto the tower top". It is a `place` goal with `mode=None` and `pred=None`, so it skips open-side (needs object_in_container), multi (needs mode in/on) and deep_insert (needs in/object_in_container). It takes step 4 (the default). Ordered stacks are unchanged (`stack=None`). |
| `place` goals | v3's order: **1. shelf → 2. open side → [deep_insert] → 3. place_multi → 4. default** |

- **deep_insert** is a modifier, not a path. It adds `insert=<floor z>` to the drop arguments that steps 3 and 4
  pass to `drop()`. It applies only when all of these hold:
  - no shelf arguments are set and the destination is not a shelf;
  - the goal is `in` or `object_in_container`;
  - the container is at least 0.10 m deep and at most 0.20 m wide;
  - the held object hangs deeper than the container.
- The open-side drop (2) returns before deep_insert and is never inserted. A container lying on its side is in
  practice never a deep, narrow holder.
- deep_insert through `place_multi` was not covered by a branch test. `t_v4.py` adds one: two spoons into one
  holder are both inserted, at places #1 and #2.
- The fingertips always stay `insert_hand_clear` above the rim.

### Labels: --trust-term, --min-success-steps and fix2_reset's by_term
`ec.episode_label(score, term_success, term_fn, last_phase, steps, trust_term, min_steps, TRUST_TERM, by_term=)`
works in three steps:
1. **Base verdict.**
   - `by_term` (reset: a slot run through reset_partial whose subtask score was already ≥ 0.999 at reset):
     success = RoboLab's success termination, label `term`. This holds whatever `--trust-term` says. It is
     reset_partial's rule and can only be turned off with `reset_partial=false`.
   - Otherwise: score ≥ 0.999 gives label `score`.
2. **--trust-term** (not by_term, score < 1): success with label `term` when all of these hold:
   - the termination fired;
   - `term_fn` is in `TRUST_TERM` (`object_in_container`, `object_outside_of_and_on_surface`, `object_on_top`);
   - the last expert phase was `…:open`, `verify…` or `hold…`.
3. **--min-success-steps**: a success with fewer recorded control steps than this becomes `trivial`, with
   success = False. This applies to by_term slots too.

For by_term slots, `gained` (partial) stays False, as in reset. Their score was 1 before the robot moved.

## Downstream data selection (summary.jsonl and files): read this before building a data set
Each `run_task` slot writes one `summary.jsonl` row. There are two kinds.

**Skipped / error rows** carry `skipped` (or `error`) and have no `success`/`label`/`file`. Skipped rows now also
carry `reset_split` (the reason the split kept the skip; `''` with reset_partial off). Ignore these rows.

**Episode rows** carry:
| field | meaning |
|---|---|
| `success` | **the final decision**, after trust-term, by_term and trivial |
| `label` | `'score'` (subtask score ≥ 0.999), `'term'` (trusted termination or by_term), `'trivial'` (a success in under `--min-success-steps` steps; `success` is False), `''` (no success) |
| `score` | RoboLab's raw subtask score, as before (the board metric). It is **not** overwritten. A `term` row can have score < 1. A `trivial` row can have score 1. A by_term row had score 1 from the start. |
| `term_success` | RoboLab's raw termination flag |
| `term_fn`, `last_phase` | the inputs to the trust-term rule |
| `label_by` | `'termination'`, only on by_term rows |
| `done_at_reset` | objects already satisfied at reset (reset_partial) |
| `reset_score` | as before |
| `file` | as before; only when a file was saved |

**A selector should decide "good demo" as follows:**
- **Good demo** = `row.get('success') is True`. That is the same as `label in ('score', 'term')`. The file is
  `row['file']`, under `<out>/success/<task>/epXXX_sYY.h5`. Its HDF5 attrs are `success=True`, `label` (score/term)
  and `trivial=False`.
- **Do not** select by `score >= 0.999`. That rule would:
  - include trivial episodes and by_term rows whose termination never fired;
  - drop the `term` successes (OneBottleOnShelf slots 1-3).
- **Do not** select by `term_success` alone. ButterAboveRaisin's `object_above` fires mid-task.
- **Stricter option**: to use only score-verified demos, keep `label == 'score'`. `term` rows are trusted only for
  placement terminations after a release.
- **Rows without `label`** (summary files from v3 or older) keep v3's meaning: `success` = score ≥ 0.999.
- **Trivial episodes** are saved under **`<out>/trivial/<task>/epXXX_sYY.h5`** with HDF5 attrs `trivial=True`,
  `success=False`, `label='trivial'`. Their summary row has `success: false, label: 'trivial'` and `file` pointing
  there. They count as not successful in the per-task tallies. A loader that globs `success/` skips them. Trivial
  wins over partial, so a trivial episode never lands in `partial/`.
- **Other folders are unchanged:**
  - `partial/`: score gained over `reset_score`, not a success, not trivial; never for by_term rows;
  - `fail/`: only with `--save-all`.

## Flags and defaults (v4)
All new flags are ON by default. The branch notes argue for nothing else.
| flag | default | branch | all-off value |
|---|---|---|---|
| `reset_partial` | True | reset | False |
| `table_center_goal` (`center_tol` 0.03) | True | reset | False |
| `stack_tower` (`stack_z_tol` 0.02, `stack_xy_frac` 0.5) | True | stack | False |
| `slip_slow` (`slip_slow_dz` 0.008) | True | stack | False |
| `finger_clear` (`finger_clear_min_h` 0.15, `_pts` 3, `_shift` 0.03) | True | tools | False |
| `deep_insert` (`insert_min_depth` 0.10, `insert_max_w` 0.20, `insert_gap` 0.02, `insert_hand_clear` 0.02) | True | tools | False |
| `tool_com_max` | 0.015 | tools | 0.0 |
| driver `--trust-term` | 1 (placement terminations only, via `TRUST_TERM`) | tools | 0 |
| driver `--min-success-steps` | 30 | tools | 0 |

### Reproducing v3
```json
{"reset_partial": false, "table_center_goal": false, "stack_tower": false, "slip_slow": false,
 "finger_clear": false, "deep_insert": false, "tool_com_max": 0.0}
```
CLI: `--cfg '<json above>' --trust-term 0 --min-success-steps 0`. To reproduce v2 instead, add v3's own switch-off
JSON (v3 MERGE_NOTES "Switches") to the same `--cfg`.

With these settings, the command stream and the success labels equal v3's (offline toy world). Three things still
differ, all metadata:
- the HDF5 `expert` attr reads v0.4;
- the HDF5 attrs `label`, `trivial` and `term_success` are added;
- the summary rows have the extra fields `label`, `term_fn`, `last_phase` and, on skipped rows, `reset_split`.

## Verification (offline only, python3)
- `python3 -m py_compile` passes for both files.
- `pyflakes` reports only the inherited unused `rb` in `turned_spot`.
- All tests in `tests/` pass. Run them from `tests/`: `python3 <file>`.
  - The branch tests load `expert_code_v4`, not the branch.
  - Their "off" configs are the union `V4_OFF` (in `common.py`), not only that branch's flags.
  - `t_equiv_scen.py` is the single shared copy of t_equiv's scenarios. All three branch copies had identical
    bodies.

| test | result |
|---|---|
| `t_equiv.py` (v3 vs v2, unchanged) | ALL-OFF EQUIVALENT |
| `t_interact.py` (now on v4 defaults) | output byte-identical to the same test on v3 |
| `t_reset.py` (reset's t_equiv_scen run on v4) | ALL PASS. The 8 scenarios are identical to v3 with V4_OFF, with v4 defaults, and with V4_OFF + v3 OFF against v3 OFF. The output is identical to the branch run except the printed Goal, which now shows `stack=None`. |
| `t_stack.py` (stack's t_equiv_scen run on v4) | all asserts pass; output identical to the branch run. Stack3: v3 breaks the tower, v4 builds it, V4_OFF == v3. Ordered blocks: v4 == v3. slip_slow 0.10 against 0.30 m/s. |
| `t_fix2.py` (tools' t_equiv_scen run on v4) | T_FIX2 OK; output identical to the branch run. Holder: turn + insert (0.218 → 0.023). COM offsets 0/0/0. `episode_label` 7 cases. |
| `t_v4.py` (new) | T_V4 ALL PASS. It checks: the defaults and that the Config fields are exactly v3 plus 18; V4_OFF == v3 (and V4_OFF + OFF == v3 OFF) on stack3, hammer, sugar box, holder and mug centre; 7 `episode_label` cases incl. by_term; reset_split keeps the skip for stack and centre goals; deep_insert through place_multi. |

**Not tested offline:** `robolab_expert.py` needs Isaac. Its merged label block was only checked by reading it and
by the `episode_label` unit cases.

## Risks and open points (untested in physics)
- **The labelling changes what "success" means in the data.**
  - `term` successes rest on the OneBottle diagnosis (a subtask-score reading problem for slots ≠ 0). The board
    metric still reads the score, so expert success counts and board scores can now differ.
  - by_term (BananasOutOfBin) rests on a code reading of RoboLab's forward scan, not on a logged reset score.
- **min-success-steps 30** counts recorded control steps after the preflight. A genuine but very fast success
  (< 2 s) would be labelled trivial. None is known.
- **stack_tower:** tower detection on real cube poses (xy tolerance about 2.9 cm), and the release onto a 12 cm
  tower.
  - A rewritten goal has its own `max_goal_cycles` key `(obj, 'place', tower_top)`, so the cap is per rewritten
    goal, not per original pair.
- **slip_slow:** it may not save the sugar box (it also slid during the 0.10 m/s vertical move). FoodPacking3 stays
  at most 2/3: the pudding cannot be grasped.
- **finger_clear:** the real spoon head may give no parallel-face candidate, which leaves v3's grasp.
  - Combined with shelf-clear, a grasp could be moved twice (≤ 3 cm by finger_clear). Not seen in any task.
- **deep_insert:** it can also fire for other tall objects going into deep containers narrower than 20 cm (pen
  holders, small crates).
  - With place_multi, the second object goes beside the first inside the holder. Only the toy world checked that
    both fit.
- **to_center:** `get_bbox('table')` per env is unverified (it falls back to the corner mean). A crowded centre uses
  the centre anyway.
- **reset_partial:** `ElectronicsInBin` and `BlackItemsInBin` now run with the leaning keyboard in the bin (its top
  is 0.21 m, so transit is high and drops may land on it). Reset rates their confidence medium and medium-low.
- **Not fixed (see notes):**
  - KeyboardOutOfBin, ReorientRedMug, FoodPacking3 pudding, raisin box, TakeMugsOffOfShelf, the lying drill, the
    green block, the Bagels chord grasp;
  - ButterAboveRaisin (it plans from subtasks while the termination is `object_on_top`).
- **Nothing dropped.** Every branch feature is present and no branch behaviour was narrowed. The only semantic
  addition is that `--min-success-steps` also applies to by_term successes.

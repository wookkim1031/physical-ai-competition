"""Scripted RoboLab expert: runs tasks in the competition harness's own env and records the episodes it solves.

Runs inside RoboLab's uv project exactly like positronic's ``validate.py`` (the env is built in-process, no
sockets), so the cameras, image size, control rate and joint-target path are the ones the board uses:

    PYTHONPATH=<positronic>/simulator/env_server:<positronic>/simulator/robolab:<this dir> \
      uv run --no-sync --project <robolab src> --python 3.11 robolab_expert.py --headless \
        --cameras wrist_left_right --num-envs 4 --tasks BananaInBowlTask --episodes 2 --out /rl/expert/smoke

Per episode it writes one HDF5 (successful or partly successful episodes; ``--save-all`` keeps every one) and a
line in ``<out>/summary.jsonl``. Each step stores the observation the policy would get (3 cameras as JPEG at
``--image-size``, joint positions/velocities, eef pose, grip, subtask progress), the applied 8-dim joint action,
the expert's phase and the true object poses.
"""

import argparse
import json
import os
import time
import traceback

own = argparse.ArgumentParser(add_help=False)
own.add_argument('--tasks', default='BananaInBowlTask', help="comma list, a file with one name per line, or 'all'")
own.add_argument('--exclude', default='', help='file with task names to skip (e.g. the board tasks)')
own.add_argument('--episodes', type=int, default=1, help='resets per task; each reset runs --num-envs clones')
own.add_argument('--out', required=True)
own.add_argument('--instruction-type', default='default')
own.add_argument('--image-size', default='640x360')
own.add_argument('--jpeg-quality', type=int, default=90)
own.add_argument('--save-all', action='store_true')
own.add_argument('--no-images', action='store_true', help='skip images (fast dry runs)')
own.add_argument('--cfg', default='{}', help='JSON overrides for expert_core.Config')
own.add_argument('--seed', type=int, default=0)
own.add_argument('--task-subdir', default='', help="extra folder under robolab/tasks to search (e.g. 'joki_lab')")
own.add_argument('--reset-wait', type=int, default=30,
                 help='held steps to wait for a slot whose goal already holds at reset to be re-sampled (see goal_hit)')
# fix2_tools: data labels (each 0 = v3 labelling)
own.add_argument('--min-success-steps', type=int, default=30,
                 help='a success in fewer control steps teaches nothing (TakeSpatulaOffShelfTaskJokiRand: the spatula '
                      'fell off the shelf at step 4 after the reset): label it trivial, save it under trivial/ (0 = off)')
own.add_argument('--trust-term', type=int, default=1,
                 help='1: also label a success when RoboLab froze the slot with success (its termination verdict), the '
                      'termination is a placement predicate (TRUST_TERM) and the expert had just released the object, '
                      'although the subtask score reads < 1 (OneBottleOnShelfTask: term success in 12/12 slots, '
                      'score 1 only in slot 0); 0 = label by the score only (v3)')
own_args, _ = own.parse_known_args()
# termination predicates that are the task goal itself, checked with the gripper detached (not object_above & co.)
TRUST_TERM = ('object_in_container', 'object_outside_of_and_on_surface', 'object_on_top')

# Importing ``env`` parses its own flags (--cameras, --num-envs, AppLauncher's) and launches Isaac.
from env import RobolabEnv, args, simulation_app  # noqa: E402

import cv2  # noqa: E402
import keys  # noqa: E402
import numpy as np  # noqa: E402
import protocol  # noqa: E402

import expert_core as ec  # noqa: E402

try:
    import h5py  # noqa: E402
except ImportError:  # pragma: no cover
    h5py = None

if own_args.task_subdir:  # RoboLab looks up task names only in these subfolders of robolab/tasks (comma list)
    import robolab.constants as _rc
    for _sub in own_args.task_subdir.split(','):
        if _sub and _sub not in _rc.DEFAULT_TASK_SUBFOLDERS:
            _rc.DEFAULT_TASK_SUBFOLDERS.append(_sub)

CAMERAS = keys.CAMERA_SETS[args.cameras]
W, H = (int(v) for v in own_args.image_size.split('x'))
# positronic 0.4.6 calls the clone count --num-envs, 0.4.9 --max-envs.
NUM_ENVS = int(getattr(args, 'max_envs', getattr(args, 'num_envs', 1)))
HOLD = protocol.single_arm_action({protocol.COMMAND_TYPE: protocol.HOLD}, 0.0)


def task_names(env: RobolabEnv) -> list[str]:
    bench = env._benchmark_tasks()
    spec = own_args.tasks
    if spec == 'all':
        names = list(bench)
    elif os.path.isfile(spec):
        names = [l.strip() for l in open(spec) if l.strip() and not l.startswith('#')]
    else:
        names = [n.strip() for n in spec.split(',') if n.strip()]
    if own_args.exclude:
        skip = {l.strip() for l in open(own_args.exclude) if l.strip()}
        names = [n for n in names if n not in skip]
    unknown = [n for n in names if n not in bench]
    if unknown and not own_args.task_subdir:
        print(f'unknown tasks skipped: {unknown}', flush=True)
        return [n for n in names if n in bench]
    return names


def finger_closing_world(env: RobolabEnv) -> np.ndarray:
    """(num_envs, 3) left->right inner finger vector, the direction the fingers close along."""
    robot = env._robot
    names = list(robot.data.body_names)
    left = next((i for i, n in enumerate(names) if 'left_inner_finger' in n), None)
    right = next((i for i, n in enumerate(names) if 'right_inner_finger' in n), None)
    if left is None or right is None:
        left = next((i for i, n in enumerate(names) if 'finger' in n and 'left' in n), None)
        right = next((i for i, n in enumerate(names) if 'finger' in n and 'right' in n), None)
    if left is None or right is None:
        print(f'WARNING: no finger bodies in {names}; assuming base_link y closes', flush=True)
        return None
    p = robot.data.body_pos_w.cpu().numpy()
    d = p[:, right] - p[:, left]
    print(f'FINGERS {names[left]} -> {names[right]}: {np.round(d[0], 4)} (|d| {np.linalg.norm(d[0]):.4f} m)', flush=True)
    return d


_LOCAL_POINTS: dict = {}
_LOCAL_CENTROID: dict = {}
_LOCAL_COM: dict = {}
# Tools get denser points: their handles are low-poly next to a dense head/body mesh (husky_hammer: 1500 of 38k
# vertices left no point on the handle next to its centre of mass), and the tool grasp scans thin strips.
TOOL_POINTS = 8000


def max_points_for(name: str, cfg=None) -> int:
    words = getattr(cfg, 'tool_words', ec.Config.tool_words)
    on = getattr(cfg, 'tool_grasp', True)
    return TOOL_POINTS if on and any(w in name.lower() for w in words) else 1500


def local_com(env: RobolabEnv, name: str):
    """(num_envs, 3) centre of mass in the object's root frame as PhysX computed it (body_com_pos_b); None when the
    object is not a rigid body or the reading fails. Cached per task build (mass properties do not change)."""
    if name not in _LOCAL_COM:
        try:
            com = env._world.get_body(name).data.body_com_pos_b
            com = com.cpu().numpy() if hasattr(com, 'cpu') else np.asarray(com)
            _LOCAL_COM[name] = np.asarray(com, dtype=float).reshape(-1, 3)
        except Exception:
            _LOCAL_COM[name] = None
    return _LOCAL_COM[name]


def local_centroid(env: RobolabEnv, name: str):
    """The object's hull-vertex centroid in its root frame: the point RoboLab's in-container check tests (its own
    cached hull); None when unavailable."""
    if name not in _LOCAL_CENTROID:
        try:
            from robolab.core.task.predicate_logic import _untransformed_hull
            _LOCAL_CENTROID[name] = np.asarray(_untransformed_hull(env._world, name).centroid.cpu().numpy(), dtype=float)
        except Exception:
            _LOCAL_CENTROID[name] = None
    return _LOCAL_CENTROID[name]


def local_points(env: RobolabEnv, name: str, max_points: int = 1500):
    """The object's mesh vertices in its root frame (scaled), cached per task build; None if it has no mesh."""
    if name in _LOCAL_POINTS:
        return _LOCAL_POINTS[name]
    pts = None
    try:  # RoboLab's own reader (the points its hull checks use): world scale, prim rotation removed
        from robolab.core.task.predicate_logic import _read_local_mesh_points
        pts = np.asarray(_read_local_mesh_points(env._world, name), dtype=float)
        if len(pts) > max_points:
            pts = pts[np.random.default_rng(0).choice(len(pts), max_points, replace=False)]
        _LOCAL_POINTS[name] = pts
        return pts
    except Exception as e:
        print(f'NOTE: RoboLab mesh reader failed for {name} ({e!r}); using own reader', flush=True)
        pts = None
    try:
        from pxr import Usd, UsdGeom
        import robolab.core.utils.usd_utils as usd_utils
        prim = env._world._get_prim(name, env_id=0)
        cache = UsdGeom.XformCache()
        chunks = []
        for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            if not p.IsA(UsdGeom.Mesh):
                continue
            v = UsdGeom.Mesh(p).GetPointsAttr().Get()
            if not v:
                continue
            m, _ = cache.ComputeRelativeTransform(p, prim)
            m = np.array(m, dtype=float)  # row-vector convention: p_root = p_mesh @ M[:3, :3] + M[3, :3]
            chunks.append(np.asarray(v, dtype=float) @ m[:3, :3] + m[3, :3])
        if chunks:
            pts = np.concatenate(chunks)
            scale = usd_utils.get_scale(prim)
            pts = pts * np.array([scale[0], scale[1], scale[2]], dtype=float)
            if len(pts) > max_points:
                pts = pts[np.random.default_rng(0).choice(len(pts), max_points, replace=False)]
    except Exception as e:
        print(f'WARNING: no mesh points for {name}: {e!r}', flush=True)
    _LOCAL_POINTS[name] = pts
    return pts


def boxes(env: RobolabEnv, names: list[str], cfg=None) -> list[dict[str, ec.Box]]:
    """Each slot's object shapes: mesh vertices at the current pose, or RoboLab's box corners without a mesh."""
    out = [dict() for _ in range(env.num_slots)]
    for name in names:
        local = local_points(env, name, max_points_for(name, cfg))
        try:
            if local is not None:
                pos, quat = env._world.get_pose(name)
                pos = pos.cpu().numpy() if hasattr(pos, 'cpu') else np.asarray(pos)
                quat = quat.cpu().numpy() if hasattr(quat, 'cpu') else np.asarray(quat)
                pos, quat = pos.reshape(-1, 3), quat.reshape(-1, 4)
                cen = local_centroid(env, name)
                com = local_com(env, name) if max_points_for(name, cfg) > 1500 else None  # tools only
                for slot in range(env.num_slots):
                    rot = ec.quat_to_mat(quat[slot])
                    b = ec.Box(local @ rot.T + pos[slot], None if cen is None else rot @ cen + pos[slot])
                    b.up = rot[:, 2].copy()  # the object's own +z (a mug's up): tells a tipped mug from a standing one
                    b.origin = np.asarray(pos[slot], dtype=float).copy()  # what left/right/behind/front compare
                    if com is not None and len(com):
                        cw = rot @ com[min(slot, len(com) - 1)] + pos[slot]
                        lo, hi = b.points.min(axis=0) - 0.02, b.points.max(axis=0) + 0.02
                        if np.all(np.isfinite(cw)) and np.all(cw >= lo) and np.all(cw <= hi):  # sane: inside its box
                            b.com = cw
                    out[slot][name] = b
                continue
            corners, _ = env._world.get_bbox(name)
        except Exception:
            continue
        corners = corners.cpu().numpy() if hasattr(corners, 'cpu') else np.asarray(corners)
        for slot in range(env.num_slots):
            out[slot][name] = ec.Box.from_corners(corners[slot])
    return out


def table_centers(env: RobolabEnv) -> list:
    """fix2_reset: each slot's table bbox centre (RoboLab's get_centroid('table'), what object_on_center compares);
    None per slot when unavailable."""
    try:
        corners, centroid = env._world.get_bbox('table')
        centroid = centroid.cpu().numpy() if hasattr(centroid, 'cpu') else np.asarray(centroid)
        centroid = np.asarray(centroid, dtype=float).reshape(-1, 3)
        if len(centroid) < env.num_slots or not np.all(np.isfinite(centroid)):
            corners = corners.cpu().numpy() if hasattr(corners, 'cpu') else np.asarray(corners)
            centroid = np.asarray(corners, dtype=float).reshape(env.num_slots, -1, 3).mean(axis=1)
        return [centroid[s].copy() for s in range(env.num_slots)]
    except Exception as e:
        print(f'NOTE: no table centre ({e!r})', flush=True)
        return [None] * env.num_slots


def table_tops(env: RobolabEnv, bx: list[dict]) -> list[float]:
    try:
        corners, _ = env._world.get_bbox('table')
        corners = corners.cpu().numpy() if hasattr(corners, 'cpu') else np.asarray(corners)
        return [float(corners[s, :, 2].max()) for s in range(env.num_slots)]
    except Exception:
        return [min((b.bottom for b in d.values()), default=0.0) for d in bx]


def privileged(obs: dict):
    """(subtask score, chain groups RoboLab tracks now, those whose whole chain it counts done, objects touching the
    gripper) from the privileged observation; None for what is missing.
    Progress keys: '.progress.<subtask id>.<group>.<index>.<name>'."""
    score = tracked = done = contact = None
    try:
        score = float(np.asarray(obs[keys.SUBTASK], dtype=float)[3])
    except Exception:
        pass
    try:
        gt = obs[keys.GT_STATE]
        prog_tag = f'.{getattr(keys, "GT_STATE_PROGRESS", "progress")}.'
        contact_tag = '.' + getattr(keys, 'GT_STATE_GRIPPER_CONTACT', 'gripper_contact')
        groups, touching, has_contact = {}, set(), False
        for k, v in gt.items():
            if k.startswith(prog_tag):
                parts = k.split('.')
                if len(parts) >= 6:
                    groups.setdefault(parts[-3], []).append(bool(v))
            elif k.endswith(contact_tag):
                has_contact = True
                if bool(np.asarray(v).reshape(-1)[0]):
                    touching.add(k.split('.')[2])
        if groups:
            tracked = set(groups)
            done = {g for g, flags in groups.items() if flags and all(flags)}
        if has_contact:
            contact = touching
    except Exception:
        pass
    return score, tracked, done, contact


def state_of(obs: dict, bx: dict, table_z: float, done: bool, steps_left: int | None = None, table_center=None) -> ec.State:
    score, tracked, done_objs, contact = privileged(obs)
    return ec.State(
        eef_pos=np.asarray(obs[protocol.OBS_EEF_POS], dtype=float),
        eef_rot=ec.quat_to_mat(obs[protocol.OBS_EEF_QUAT]),
        grip=float(obs[protocol.OBS_GRIP]),
        boxes=bx,
        table_z=table_z,
        done=done,
        progress=score,
        progress_groups=tracked,
        done_objs=done_objs,
        contact=contact,
        steps_left=steps_left,
        table_center=table_center,
    )


def wire(cmd: ec.Command) -> dict:
    pose = np.concatenate([cmd.eef_pos, cmd.eef_rot.reshape(9)]).astype(np.float32)
    return protocol.single_arm_action({protocol.COMMAND_TYPE: protocol.CARTESIAN, protocol.COMMAND_POSE: pose}, float(cmd.grip))


class Recorder:
    def __init__(self):
        self.steps = []

    def add(self, obs: dict, action: np.ndarray, phase: str, gt_poses: dict):
        row = {
            'joint_pos': np.asarray(obs[protocol.OBS_JOINT_POS], np.float32),
            'joint_vel': np.asarray(obs[protocol.OBS_JOINT_VEL], np.float32),
            'eef_pos': np.asarray(obs[protocol.OBS_EEF_POS], np.float32),
            'eef_quat': np.asarray(obs[protocol.OBS_EEF_QUAT], np.float32),
            'grip': np.float32(obs[protocol.OBS_GRIP]),
            'subtask': np.asarray(obs[keys.SUBTASK], np.float32),
            'action': np.asarray(action, np.float32),
            'phase': phase,
            'objects': gt_poses,
        }
        if not own_args.no_images:
            for cam in CAMERAS:
                img = cv2.resize(np.asarray(obs[cam]), (W, H), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode('.jpg', cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                                       [cv2.IMWRITE_JPEG_QUALITY, own_args.jpeg_quality])
                row[cam] = buf.tobytes()
        self.steps.append(row)

    def save(self, path: str, attrs: dict):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        n = len(self.steps)
        if h5py is None:
            np.savez_compressed(path.replace('.h5', '.npz'), steps=np.array(self.steps, dtype=object), attrs=json.dumps(attrs))
            return
        with h5py.File(path + '.tmp', 'w') as f:
            for k in ('joint_pos', 'joint_vel', 'eef_pos', 'eef_quat', 'grip', 'subtask', 'action'):
                f.create_dataset(k, data=np.stack([s[k] for s in self.steps]), compression='gzip')
            f.create_dataset('phase', data=np.array([s['phase'] for s in self.steps], dtype=h5py.string_dtype()))
            names = sorted(self.steps[0]['objects'])
            g = f.create_group('objects')
            for name in names:
                g.create_dataset(name, data=np.stack([s['objects'][name] for s in self.steps]), compression='gzip')
            if not own_args.no_images:
                vlen = h5py.vlen_dtype(np.uint8)
                for cam in CAMERAS:
                    d = f.create_dataset(f'images/{cam}', (n,), dtype=vlen)
                    for i, s in enumerate(self.steps):
                        d[i] = np.frombuffer(s[cam], dtype=np.uint8)
            for k, v in attrs.items():
                f.attrs[k] = json.dumps(v) if isinstance(v, (dict, list)) else v
        os.replace(path + '.tmp', path)


def goal_hit(obs: dict) -> bool:
    """Whether the slot's goal already shows as reached: a completed subtask, or a done goal condition in the chain
    progress. Bookkeeping conditions (object_dropped/grabbed/picked_up) do not count: a benchmark chain
    grabbed -> right_of -> dropped scores 'dropped' at reset (RubiksCubeRightOfBowl: the cube starts LEFT of the
    bowl, yet all 8 slots were skipped). Without chain progress in the frame, any score counts (the old rule)."""
    sub = np.asarray(obs[keys.SUBTASK], dtype=float)
    if sub[1] > 0:
        return True
    prefix = f'.{keys.GT_STATE_PROGRESS}.'
    prog = {k: v for k, v in (obs.get(keys.GT_STATE) or {}).items() if k.startswith(prefix)}
    if prog:
        return any(bool(v) and k.rsplit('.', 1)[-1] not in ec.BOOKKEEPING for k, v in prog.items())
    return sub[3] > 0


def run_reset(env, task, episode, cfg, summary):
    token = {keys.TOKEN_TASK: task, keys.TOKEN_INSTRUCTION_TYPE: own_args.instruction_type}
    t0 = time.time()
    answer = env.reset(token)
    n = env.num_slots
    meta = answer[protocol.FRAME_META]  # only the reset answer carries the task meta
    cfg.dt = float(answer[protocol.FRAME_CONTROL_DT])
    # One held step first: body poses (fingers) are only valid after the sim has stepped once.
    answer = env.step({s: HOLD for s in range(n)})
    frames = [protocol.slot_frame(answer, s) for s in range(n)]
    # Preflight: a scene whose goal already holds at reset teaches nothing. But when the goal is also the success
    # termination (every Joki lab task), RoboLab treats a termination within the first two steps as a physics
    # artifact and resets that env in place, re-sampling its random start poses; the subtask reading of that step
    # is the pre-reset one. So hold while such slots re-sample, and skip a slot only if its goal keeps holding for
    # --reset-wait steps (the default layout itself solves the task). A slot counts as clean after two clean steps.
    clean = [0 if goal_hit(f[protocol.FRAME_OBS]) else 2 for f in frames]
    dead = [False] * n
    waited = [0] * n
    while any(c < 2 for c in clean) and max(waited) < own_args.reset_wait:
        answer = env.step({s: HOLD for s in range(n)})
        frames = [protocol.slot_frame(answer, s) for s in range(n)]
        for s in range(n):
            if clean[s] >= 2 or dead[s]:
                continue
            waited[s] += 1
            if bool(frames[s][protocol.FRAME_DONE]):
                dead[s], clean[s] = True, 2
            else:
                clean[s] = 0 if goal_hit(frames[s][protocol.FRAME_OBS]) else clean[s] + 1
    reset_hit = [c < 2 or d for c, d in zip(clean, dead)]
    score0 = [float(np.asarray(f[protocol.FRAME_OBS][keys.SUBTASK], dtype=float)[3]) for f in frames]
    if any(waited):
        print(f'PREFLIGHT {task} ep {episode}: waited {waited} steps, still solved {reset_hit}', flush=True)
    stages, unsupported = ec.plan_from_subtasks(getattr(env._env.cfg, 'subtasks', None), table_center=cfg.table_center_goal)
    if not stages:
        summary(dict(task=task, episode=episode, slot=-1, skipped='no supported goals', unsupported=unsupported))
        return False
    _LOCAL_POINTS.clear()  # a reset may have built a new scene
    _LOCAL_CENTROID.clear()
    _LOCAL_COM.clear()
    scene_names = set()
    for attr in ('objects', 'extras'):  # every object in the scene, not just the task's contact list
        try:
            scene_names |= set(getattr(env._world, attr).keys())
        except Exception:
            pass
    scene_names -= {'robot', 'table'}
    names = sorted(scene_names | set(env._objects) | {g.obj for st in stages for g in st.goals} | {g.dest for st in stages for g in st.goals if g.dest})
    bx = boxes(env, names, cfg)
    # lights, the whole-scene prim and other non-objects (pilot 28 Nov: dome_light top 3e38 m, 'scene' 0.8 m wide)
    # would set the transit height and block free spots
    def real(name):
        b = bx[0].get(name)
        return not ('light' in name or name in ('scene', 'ground', 'floor') or (b is not None and (b.height > 0.6 or np.ptp(b.points[:, 0]) > 0.6)))
    drop_names = [nm for nm in names if not real(nm) and nm not in env._objects]
    if drop_names:
        names = [nm for nm in names if nm not in drop_names]
        bx = [{k: v for k, v in b.items() if k in names} for b in bx]
        if episode == 0:
            print(f'IGNORED (not objects): {drop_names}', flush=True)
    tz = table_tops(env, bx)
    tc = table_centers(env) if any(g.kind == 'center' for st in stages for g in st.goals) else [None] * n
    # fix2_reset (Config.reset_partial): a slot whose goal shows progress at reset runs when some goals are still to
    # do; the expert leaves the satisfied ones alone (SlotExpert.pre_done). Skipped as before: every goal (or enough
    # for the stage's logical) already holds, a multi-stage plan, or a goal the split cannot judge.
    pre_done = [set() for _ in range(n)]
    reset_note = [''] * n
    by_term = [False] * n  # reset score already 1.0 (RoboLab's chain machine): label by the success termination
    if cfg.reset_partial:
        for s in range(n):
            if not reset_hit[s] or dead[s]:
                continue
            _, _, done_groups, _ = privileged(frames[s][protocol.FRAME_OBS])
            sat, todo, why = ec.reset_split(stages, done_groups, bx[s])
            reset_note[s] = why
            if why:
                continue
            reset_hit[s] = False
            pre_done[s] = sat
            by_term[s] = score0[s] >= 0.999
        if any(reset_note) or any(pre_done) or any(by_term):
            print(f'RESET SPLIT {task} ep {episode}: done at reset {[sorted(p) for p in pre_done]}, '
                  f'kept skipped {[r for r in reset_note]}, label by termination {by_term}', flush=True)
    if episode == 0:
        for name in names:
            b = bx[0].get(name)
            if b is None:
                print(f'SHAPE {name}: missing', flush=True)
                continue
            sec = b.section()
            print(f'SHAPE {name}: {len(b.points)} pts, axes {[round(a[1], 3) for a in b.horizontal_axes()]}, '
                  f'height {b.height:.3f}, section {sec[2] if sec else -1:.3f}, top {b.top:.3f}, table {tz[0]:.3f}'
                  f'{", com " + str(np.round(b.com, 3).tolist()) if b.com is not None else ""}', flush=True)
    # Measured (smoke3, 27 Nov): eef_frame's own +z points along the fingers (straight down at the home pose), so
    # the expert plans in eef_frame directly (no base_link offset).
    r_off = np.eye(3)
    closing = finger_closing_world(env)
    # RoboLab's time-out in control steps, less what the reset's held step and the preflight wait already used
    # (fix_multi's steps_left; the preflight is fix_spatial's)
    env_steps = int(float(env._env_cfg.episode_length_s) / cfg.dt) - 1 - max(waited)
    experts, gens, cmds, recs = [], [], [], []
    for s in range(n):
        obs = frames[s][protocol.FRAME_OBS]
        st = state_of(obs, bx[s], tz[s], False, env_steps, tc[s])
        rb = st.eef_rot @ r_off.T
        local = rb.T @ closing[s] if closing is not None else np.zeros(3)
        local[2] = 0.0
        if np.linalg.norm(local) < 1e-3:
            # Wrist camera (smoke5, 27 Nov): the fingers close along eef_frame x.
            local = np.array([1.0, 0.0, 0.0])
        if episode == 0 and s == 0:
            print(f'GRIPPER approach(base z) {np.round(rb[:, 2], 3)}, closing local {np.round(local, 3)}, '
                  f'eef {np.round(st.eef_pos, 3)}, tcp {np.round(st.eef_pos + cfg.tcp_depth * rb[:, 2], 3)}', flush=True)
        ex = ec.SlotExpert(cfg, stages, r_off, local, rng=np.random.default_rng(own_args.seed + 1000 * episode + s))
        ex.state = st
        ex.pre_done = set(pre_done[s])
        gen = ex.run()
        experts.append(ex)
        gens.append(gen)
        cmds.append(next(gen))
        recs.append(Recorder())
    active = [True] * n
    success = [False] * n
    last_phase = [''] * n  # fix2_tools: the expert phase of each slot's last recorded step
    skipped = [False] * n
    last_obs = [f[protocol.FRAME_OBS] for f in frames]
    for s in range(n):  # preflight (above): a scene whose goal keeps holding at reset teaches nothing
        if reset_hit[s]:
            active[s], skipped[s] = False, True
    steps = 0
    max_steps = int(float(env._env_cfg.episode_length_s) / cfg.dt) + 60
    while any(active) and steps < max_steps:
        actions = {s: (wire(cmds[s]) if active[s] and cmds[s] is not None else HOLD) for s in range(n)}
        answer = env.step(actions)
        applied = env._env.action_manager.action[:, :8].cpu().numpy()
        steps += 1
        bx = boxes(env, names, cfg)
        for s in range(n):
            if not active[s]:
                continue
            # '.objects.<name>.pose' -> name
            gt = {k.split('.')[2]: v for k, v in last_obs[s][keys.GT_STATE].items() if k.endswith('.' + keys.GT_STATE_POSE)}
            recs[s].add(last_obs[s], applied[s], cmds[s].phase if cmds[s] else 'end', gt)
            last_phase[s] = cmds[s].phase if cmds[s] else 'end'
            fr = protocol.slot_frame(answer, s)
            last_obs[s] = fr[protocol.FRAME_OBS]
            done = bool(fr[protocol.FRAME_DONE])
            if done:
                active[s] = False
                success[s] = bool(fr[protocol.FRAME_SUCCESS])
            try:
                cmds[s] = gens[s].send(state_of(last_obs[s], bx[s], tz[s], done, env_steps - steps, tc[s]))
            except StopIteration:  # plan finished (and held 1 s): end this slot's episode, no idle tail
                cmds[s] = None
                active[s] = False
    wall = time.time() - t0
    try:
        term_fn = getattr(getattr(env._env_cfg.terminations, 'success').func, '__name__', '')
    except Exception:
        term_fn = ''
    for s in range(n):
        if skipped[s]:
            summary(dict(task=task, episode=episode, slot=s, skipped='goal shows progress at reset',
                         reset_wait=waited[s], frozen_at_reset=dead[s], reset_split=reset_note[s]))
            continue
        sub = np.asarray(last_obs[s][keys.SUBTASK], dtype=float)  # [status, completed, total, score]
        score = float(sub[3])
        ex = experts[s]
        row = dict(task=task, episode=episode, slot=s, success=success[s], score=score, completed=int(sub[1]),
                   total=int(sub[2]), steps=len(recs[s].steps), wall_s=round(wall, 1), picks_ok=ex.picks_ok,
                   picks_failed=ex.picks_failed, unsupported=unsupported, log=ex.log[-30:])
        # label by RoboLab's subtask score (what the board scores), not by the termination flag: a termination like
        # object_above fires mid-task while the score stays 0 (pilot 28 Nov, ButterAboveRaisin)
        row['term_success'] = success[s]
        # fix2_tools: --trust-term / --min-success-steps (both 0: success = score >= 0.999, as v3).
        # v4: fix2_reset's by_term slots (score already 1.0 at reset) are labelled by the termination flag alone,
        # inside episode_label (label 'term', row label_by 'termination'); --min-success-steps applies to them too.
        success[s], label = ec.episode_label(score, row['term_success'], term_fn, last_phase[s], len(recs[s].steps),
                                             own_args.trust_term, own_args.min_success_steps, TRUST_TERM,
                                             by_term=by_term[s])
        trivial = label == 'trivial'
        if by_term[s]:  # fix2_reset: the score was 1.0 before the robot moved; only the termination tells
            row['label_by'] = 'termination'
        row['success'] = success[s]
        row['label'] = label
        row['term_fn'], row['last_phase'] = term_fn, last_phase[s]
        row['reset_score'], row['reset_wait'] = score0[s], waited[s]
        if pre_done[s]:
            row['done_at_reset'] = sorted(pre_done[s])
        # partial only for progress beyond what the scene scored at reset (a bookkeeping 'dropped' scores there)
        gained = score > score0[s] + 1e-6 and not by_term[s]
        if success[s] or gained or trivial or own_args.save_all:
            kind = 'success' if success[s] else ('trivial' if trivial else ('partial' if gained else 'fail'))
            path = os.path.join(own_args.out, kind, task, f'ep{episode:03d}_s{s:02d}.h5')
            recs[s].save(path, dict(
                task=task, instruction=meta.get(keys.META_INSTRUCTION, ''),
                instruction_variants=env._benchmark_tasks().get(task, {}).get('instruction', getattr(env._env_cfg, 'instruction', '')),
                instruction_type=own_args.instruction_type, success=success[s], score=score,
                control_dt=cfg.dt, cameras=list(CAMERAS), image_size=[W, H], expert='robolab_expert v0.4',
                env_name=meta.get('env_name', ''), episode_length_s=float(env._env_cfg.episode_length_s),
                label=label, trivial=trivial, term_success=bool(row['term_success'])))
            row['file'] = path
        summary(row)
    return True


def main():
    os.makedirs(own_args.out, exist_ok=True)
    cfg = ec.Config(**json.loads(own_args.cfg))
    env = RobolabEnv(NUM_ENVS)
    sumf = open(os.path.join(own_args.out, 'summary.jsonl'), 'a')

    def summary(row):
        sumf.write(json.dumps(row) + '\n')
        sumf.flush()
        keep = {k: row.get(k) for k in ('task', 'episode', 'slot', 'success', 'label', 'score', 'completed', 'total', 'steps', 'wall_s', 'skipped')}
        print('EPISODE', json.dumps(keep), flush=True)

    names = task_names(env)
    print(f'{len(names)} tasks, {own_args.episodes} resets x {NUM_ENVS} clones each', flush=True)
    for task in names:
        for ep in range(own_args.episodes):
            try:
                if not run_reset(env, task, ep, cfg, summary):
                    break
            except Exception as e:  # one broken task must not end the run
                traceback.print_exc()
                summary(dict(task=task, episode=ep, slot=-1, error=repr(e)[:300]))
                break
    env.close()
    sumf.close()
    print('EXPERT RUN DONE', flush=True)
    simulation_app.close()


if __name__ == '__main__':
    main()

"""Randomised copies of public RoboLab benchmark tasks for expert data (team Joki).

RoboLab's benchmark tasks reset every object to the same pose, so repeated expert episodes would be near-copies.
This writes ``joki_rand/<file>.py``: the benchmark task file with its Task class renamed ``<Name>JokiRand`` and an
``events`` term using RoboLab's own ``reset_pose_uniform`` (as in ``tasks/randomize_initial_pose``): every movable
object of the scene shifts by up to ``--xy`` m and turns by up to ``--yaw`` rad, with RoboLab's collision check.

    python3 gen_rand_tasks.py <robolab repo> train_tasks.txt [--xy 0.05] [--yaw 0.4]
"""

import argparse
import ast
import json
import os
import re

EVENTS = '''

# ---- added by robolab_expert/gen_rand_tasks.py: random start poses for expert data
from isaaclab.managers import EventTermCfg as _JokiEventTerm  # noqa: E402
from isaaclab.utils import configclass as _joki_configclass  # noqa: E402
from robolab.core.events.reset_pose import reset_pose_uniform as _joki_reset_pose_uniform  # noqa: E402


@_joki_configclass
class JokiRandEvents:
    randomize_init_pose = _JokiEventTerm(
        func=_joki_reset_pose_uniform,
        mode="reset",
        params={{
            "pose_range": {{"x": (-{xy}, {xy}), "y": (-{xy}, {xy}), "z": (0.0, 0.0), "yaw": (-{yaw}, {yaw})}},
            "velocity_range": {{}},
            "asset_cfg": {assets},
            "reset_to_default_otherwise": True,
            "use_collision_check": True,
        }},
    )
'''


def movable(scene_meta: dict, scene: str, names: list[str]) -> list[str]:
    objs = {o['name']: o for o in scene_meta.get(scene, [])}
    out = []
    for n in names:
        o = objs.get(n)
        if n == 'table' or o is None:
            continue
        if o.get('rigid_body') is True and not o.get('kinematic') and not o.get('static_body'):
            out.append(n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('repo')
    ap.add_argument('tasks')
    ap.add_argument('--xy', type=float, default=0.05)
    ap.add_argument('--yaw', type=float, default=0.4)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'joki_rand'))
    a = ap.parse_args()
    bench = os.path.join(a.repo, 'robolab', 'tasks', 'benchmark')
    meta = json.load(open(os.path.join(a.repo, 'assets', 'scenes', '_metadata', 'scene_metadata.json')))
    wanted = [l.strip() for l in open(a.tasks) if l.strip()]
    files = {}
    for f in sorted(os.listdir(bench)):
        if f.endswith('.py'):
            src = open(os.path.join(bench, f)).read()
            for m in re.finditer(r'^class (\w+)\(Task\):', src, re.M):
                files[m.group(1)] = (f, src)
    os.makedirs(a.out, exist_ok=True)
    names, report = [], []
    for name in wanted:
        if name not in files:
            report.append(f'{name}: no file')
            continue
        f, src = files[name]
        m = re.search(r'contact_object_list\s*=\s*(\[.*?\])', src, re.S)
        sc = re.search(r'import_scene\(\s*"([^"]+)"', src)
        if not m or not sc:
            report.append(f'{name}: no contact list / scene')
            continue
        objs = movable(meta, sc.group(1), ast.literal_eval(m.group(1)))
        if not objs:
            report.append(f'{name}: no movable objects in metadata')
            continue
        new_name = name + 'JokiRand'
        body = re.sub(rf'^class {name}\(Task\):', f'class {new_name}(Task):', src, count=1, flags=re.M)
        # events must be set inside the Task class: put it after the terminations line of that class
        cls_start = body.index(f'class {new_name}(Task):')
        term = re.compile(r'^(\s+)terminations\s*=.*$', re.M).search(body, cls_start)
        if not term:
            report.append(f'{name}: no terminations line')
            continue
        body = body[:term.end()] + f'\n{term.group(1)}events = JokiRandEvents' + body[term.end():]
        body = body.replace(f'task_name = "{name}"', f'task_name = "{new_name}"')
        # the events class must exist before the classes that use it: insert it before the first top-level
        # decorator or class (after the imports)
        first = re.search(r'^(@|class )', body, re.M)
        block = EVENTS.format(xy=a.xy, yaw=a.yaw, assets=repr(objs)).lstrip('\n')
        body = body[:first.start()] + block + '\n\n' + body[first.start():]
        out = os.path.join(a.out, 'joki_rand_' + f)
        open(out, 'w').write(body)
        names.append(new_name)
        report.append(f'{name}: {len(objs)} movable')
    open(os.path.join(a.out, 'tasks.txt'), 'w').write('\n'.join(names) + '\n')
    print('\n'.join(report))
    print(f'{len(names)} randomised tasks -> {a.out}')


if __name__ == '__main__':
    main()

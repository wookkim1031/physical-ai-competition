"""Offline check of expert_core with a toy kinematic world (no Isaac): the gripper goes where it is commanded,
an object between closed fingers moves with them, a released object drops onto what is below it.

    python3 test_expert_core.py
"""

import math
from functools import partial

import numpy as np

import expert_core as ec

R_OFF = ec.quat_to_mat((0.5, -0.5, 0.5, -0.5))  # RoboLab's EEF_OFFSET_ROT
TABLE = 0.0


def box_corners(center, size, yaw=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    out = []  # a lattice through the box, like mesh vertices
    g = np.linspace(-0.5, 0.5, 7)
    for dx in g:
        for dy in g:
            for dz in g:
                out.append(np.asarray(center) + r @ (np.array([dx, dy, dz]) * size))
    return np.array(out)


def banana_points(center, length=0.19, thick=0.038, bend=0.05, yaw=0.0):
    # a curved banana: an arc of discs; its bounding box is far wider than its cross-section
    c, s = math.cos(yaw), math.sin(yaw)
    r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    pts = []
    for u in np.linspace(-0.5, 0.5, 25):
        x = u * length
        y = bend * (1 - (2 * u) ** 2)
        for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
            pts.append(np.asarray(center) + r @ np.array([x, y + 0.5 * thick * math.cos(a), 0.5 * thick * math.sin(a)]))
    return np.array(pts)


class ToyWorld:
    def __init__(self, objects, closing_local=(0.0, 1.0, 0.0)):
        self.objs = {k: dict(center=np.array(v[0], float), size=np.array(v[1], float), yaw=v[2]) for k, v in objects.items()}
        self.closing_local = np.array(closing_local)
        rbase = np.diag([1.0, -1.0, -1.0])  # fingers pointing down
        self.eef_rot = rbase @ R_OFF
        self.eef_pos = np.array([0.4, 0.0, 0.45])
        self.grip = 0.0
        self.held = None

    def boxes(self):
        return {k: ec.Box.from_corners(box_corners(o['center'], o['size'], o['yaw'])) for k, o in self.objs.items()}

    def tcp(self, depth):
        return self.eef_pos + depth * (self.eef_rot @ R_OFF.T)[:, 2]

    def state(self, done=False):
        return ec.State(self.eef_pos.copy(), self.eef_rot.copy(), self.grip, self.boxes(), TABLE, done)

    def apply(self, cmd: ec.Command, depth):
        self.eef_pos, self.eef_rot = cmd.eef_pos.copy(), cmd.eef_rot.copy()
        tcp = self.tcp(depth)
        if cmd.grip > 0.5 and self.grip < 0.5 and self.held is None:
            for k, o in self.objs.items():
                if k in ('bin', 'plate'):
                    continue
                rel = tcp - o['center']
                if np.all(np.abs(rel[:2]) < o['size'][:2] / 2 + 0.01) and abs(rel[2]) < o['size'][2] / 2 + 0.01:
                    self.held = (k, rel)
        if cmd.grip < 0.5 and self.held is not None:  # drop onto whatever is below
            k = self.held[0]
            o = self.objs[k]
            floor = TABLE
            for name, d in self.objs.items():
                if name != k and np.all(np.abs(o['center'][:2] - d['center'][:2]) < d['size'][:2] / 2):
                    floor = max(floor, d['center'][2] - d['size'][2] / 2 + 0.01 if name == 'bin' else d['center'][2] + d['size'][2] / 2)
            o['center'][2] = floor + o['size'][2] / 2
            self.held = None
        self.grip = cmd.grip
        if self.held is not None:
            k, rel = self.held
            self.objs[k]['center'] = tcp - rel


def in_bin(world, name):
    o, b = world.objs[name], world.objs['bin']
    return bool(np.all(np.abs(o['center'][:2] - b['center'][:2]) < b['size'][:2] / 2) and o['center'][2] < b['center'][2] + b['size'][2] / 2)


def run(world, stages, max_steps=3000):
    cfg = ec.Config()
    ex = ec.SlotExpert(cfg, stages, R_OFF, world.closing_local)
    ex.state = world.state()
    gen = ex.run()
    cmd = next(gen)
    phases = []
    for _ in range(max_steps):
        world.apply(cmd, cfg.tcp_depth)
        phases.append(cmd.phase.split(':')[0])
        if ex.log and ex.log[-1] == 'plan finished':
            break
        cmd = gen.send(world.state())
    return ex, phases


def test_two_items_into_bin():
    w = ToyWorld({
        'banana': ([0.45, 0.15, 0.02], [0.18, 0.04, 0.04], 0.6),
        'spoon': ([0.55, -0.10, 0.008], [0.16, 0.025, 0.016], -0.3),  # thin object
        'bin': ([0.40, -0.35, 0.06], [0.25, 0.20, 0.12], 0.0),
    })
    stages = [ec.Stage([ec.Goal('banana', 'place', 'bin'), ec.Goal('spoon', 'place', 'bin')])]
    ex, phases = run(w, stages)
    assert in_bin(w, 'banana') and in_bin(w, 'spoon'), (w.objs, ex.log)
    assert ex.picks_failed == 0, ex.log
    tips = [p for p in phases]
    print(f'  two items into bin: OK ({len(phases)} steps = {len(phases) / 15:.1f} s)')


def test_topdown_closing_axis():
    w = ToyWorld({'block': ([0.5, 0.0, 0.03], [0.06, 0.03, 0.06], 0.0)})
    ex = ec.SlotExpert(ec.Config(), [], R_OFF, w.closing_local)
    ex.state = w.state()
    ex.cmd_rbase = ex.r_base(w.eef_rot)
    for yaw in (0.0, 0.7, -1.2, 2.5):
        n = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        r = ex.topdown(n)
        assert np.allclose(r[:, 2], [0, 0, -1], atol=1e-9)
        assert abs(abs(float(np.dot(r @ ex.closing_local, n))) - 1) < 1e-9
        assert np.allclose(r.T @ r, np.eye(3), atol=1e-9) and np.linalg.det(r) > 0
    print('  top-down grasp rotations: OK')


def test_box_axes_and_thin_grasp_height():
    b = ec.Box.from_corners(box_corners([0.5, 0.1, 0.008], [0.16, 0.025, 0.016], 0.4))
    (n, ln), (_, lw) = b.horizontal_axes()
    assert abs(ln - 0.025) < 1e-6 and abs(lw - 0.16) < 1e-6
    assert abs(abs(np.dot(n, [-math.sin(0.4), math.cos(0.4), 0])) - 1) < 1e-6
    cfg = ec.Config()
    ex = ec.SlotExpert(cfg, [], R_OFF, (0, 1, 0))
    ex.state = ec.State(np.zeros(3), np.eye(3), 0.0, {}, 0.0)
    ex.cmd_rbase = np.diag([1.0, -1.0, -1.0])
    tcp, _, _ = ex.grasp_pose(b, 0)
    tip_z = tcp[2] - (cfg.tip_length - cfg.tcp_depth)
    assert tip_z >= cfg.tip_clear - 1e-9 and tip_z < 0.012, tip_z
    print(f'  thin object: fingertips {tip_z * 1000:.1f} mm above the table: OK')


def test_curved_banana_section():
    pts = banana_points([0.5, 0.0, 0.02], yaw=0.5)
    b = ec.Box(pts)
    xy, n, width, top, bottom = b.section()
    assert width < 0.05, width  # the cross-section, not the 0.09 m bounding box
    assert np.ptp(pts[:, 1]) > 0.09 or np.ptp(pts[:, 0]) > 0.09
    # the grasp point lies on the banana's middle (its arc apex), not in the empty space inside the curve
    apex = np.array([0.5, 0.0]) + np.array([[math.cos(0.5), -math.sin(0.5)], [math.sin(0.5), math.cos(0.5)]]) @ np.array([0.0, 0.05])
    assert np.linalg.norm(xy - apex) < 0.01, (xy, apex)
    print(f'  curved banana: section {width * 1000:.0f} mm wide, grasp on the banana: OK')


def test_out_of_bin_onto_table():
    w = ToyWorld({
        'cube': ([0.45, -0.30, 0.04], [0.04, 0.04, 0.04], 0.0),
        'bin': ([0.45, -0.30, 0.06], [0.25, 0.20, 0.12], 0.0),
    })
    w.objs['cube']['center'][2] = 0.03  # resting on the bin floor
    ex, _ = run(w, [ec.Stage([ec.Goal('cube', 'table', 'bin')])])
    o = w.objs['cube']
    assert not in_bin(w, 'cube') and abs(o['center'][2] - 0.02) < 1e-6, (o, ex.log)
    print('  cube out of the bin onto the table: OK')


def test_left_of_reference():
    w = ToyWorld({
        'marker': ([0.50, -0.10, 0.01], [0.13, 0.02, 0.02], 0.3),
        'mug': ([0.50, 0.05, 0.05], [0.08, 0.08, 0.10], 0.0),
    })
    ex, _ = run(w, [ec.Stage([ec.Goal('marker', 'rel', 'mug', (0.0, 1.0))])])
    d = w.objs['marker']['center'][:2] - w.objs['mug']['center'][:2]
    assert d[1] > 0 and abs(d[0]) < d[1], (d, ex.log)  # RoboLab: inside the 45 degree cone on the robot's left
    print(f'  marker left of the mug ({d[1] * 100:.0f} cm): OK')


def test_stack_blocks():
    w = ToyWorld({
        'red': ([0.45, 0.10, 0.025], [0.05, 0.05, 0.05], 0.0),
        'green': ([0.55, -0.12, 0.025], [0.05, 0.05, 0.05], 0.4),
    })
    ex, _ = run(w, [ec.Stage([ec.Goal('green', 'place', 'red')])])
    g, r = w.objs['green']['center'], w.objs['red']['center']
    assert np.linalg.norm(g[:2] - r[:2]) < 0.01 and abs(g[2] - 0.075) < 1e-6, (g, r, ex.log)
    print('  green block stacked on red: OK')


def test_wide_object_is_refused():
    w = ToyWorld({'box': ([0.5, 0.0, 0.05], [0.20, 0.15, 0.10], 0.0), 'bin': ([0.4, -0.35, 0.06], [0.25, 0.2, 0.12], 0.0)})
    ex, _ = run(w, [ec.Stage([ec.Goal('box', 'place', 'bin')])])
    assert any('wider than the gripper' in l for l in ex.log), ex.log
    print('  too-wide object refused: OK')


def test_plan_from_subtasks():
    def object_grabbed(env=None, object=None):
        pass

    def object_in_container(env=None, object=None, container=None):
        pass

    def object_left_of(env=None, object=None, reference_object=None):
        pass

    def object_dropped(env=None, object=None):
        pass

    def object_upright(env=None, object=None):
        pass

    def stacked(env=None, objects=None, order=None):
        pass

    class Sub:
        def __init__(self, conditions, logical='all', K=None):
            self.conditions, self.logical, self.K = conditions, logical, K

    subs = [
        Sub({'banana': [(partial(object_grabbed, object='banana'), 0.0), (partial(object_in_container, object='banana', container='bowl'), 1.0)],
             'apple': [(partial(object_grabbed, object='apple'), 0.0), (partial(object_in_container, object='apple', container='bowl'), 1.0)]}, 'any'),
        Sub({'mug': [(partial(object_grabbed, object='mug'), 0.0), (partial(object_left_of, object='mug', reference_object='plate'), 1.0),
                     (partial(object_dropped, object='mug'), 0.0)]}),
        Sub({'stack': [(partial(stacked, objects=['red', 'green', 'blue'], order='bottom_to_top'), 1.0)]}),
        Sub({'jug': [(partial(object_upright, object='jug'), 1.0)]}),
    ]
    stages, unsupported = ec.plan_from_subtasks(subs)
    assert len(stages) == 3 and stages[0].logical == 'any' and {g.obj for g in stages[0].goals} == {'banana', 'apple'}
    assert stages[0].goals[0].dest == 'bowl' and unsupported == ['object_upright']
    assert stages[1].goals[0].kind == 'rel' and stages[1].goals[0].direction == (0.0, 1.0)
    assert [(g.obj, g.dest) for g in stages[2].goals] == [('green', 'red'), ('blue', 'green')]
    # RoboLab splits a flat list [grabbed, left_of, dropped] into one group per condition: one goal, no stray lift
    flat = [Sub({'0': [(partial(object_grabbed, object='cube'), 1.0)],
                 '1': [(partial(object_left_of, object='cube', reference_object='bowl'), 1.0)],
                 '2': [(partial(object_dropped, object='cube'), 1.0)]})]
    st2, uns2 = ec.plan_from_subtasks(flat)
    assert [(g.obj, g.kind, g.dest) for g in st2[0].goals] == [('cube', 'rel', 'bowl')] and uns2 == [], (st2, uns2)
    print('  task file -> plan: OK')


def mug_points(center, r=0.045, h=0.10, handle=True):
    pts = []
    for z in np.linspace(0, h, 11):
        for a in np.linspace(0, 2 * math.pi, 48, endpoint=False):
            for rr in (r, r - 0.005):
                pts.append([center[0] + rr * math.cos(a), center[1] + rr * math.sin(a), center[2] + z])
    if handle:  # handle on +y
        for z in np.linspace(0.02, 0.08, 7):
            for x in np.linspace(-0.01, 0.01, 3):
                pts.append([center[0] + x, center[1] + r + 0.03, center[2] + z])
    return np.array(pts)


def test_rim_grasp_mug():
    b = ec.Box(mug_points([0.5, 0.1, 0.0]))
    cfg = ec.Config()
    ex = ec.SlotExpert(cfg, [], R_OFF, (0, 1, 0))
    ex.state = ec.State(np.zeros(3), np.eye(3), 0.0, {}, 0.0)
    ex.cmd_rbase = np.diag([1.0, -1.0, -1.0])
    tcp, r, _ = ex.grasp_pose(b, 0, 'ceramic_mug')
    d = tcp[:2] - np.array([0.5, 0.1])
    assert 0.03 < np.linalg.norm(d) < 0.045, d  # on the wall
    assert d[1] < 0.03, d  # not on the handle side
    assert abs(tcp[2] - (0.10 - cfg.rim_depth)) < 1e-6, tcp
    closing = r @ ex.closing_local
    assert abs(abs(float(np.dot(closing[:2], d / np.linalg.norm(d)))) - 1) < 0.05  # radial
    print('  mug grasped by the rim, away from the handle: OK')


def test_narrow_part_of_wide_toy():
    pts = []
    for x in np.linspace(-0.07, 0.03, 21):  # 12 cm wide body
        for y in np.linspace(-0.06, 0.06, 13):
            for z in (0.0, 0.06):
                pts.append([0.5 + x, y, z])
    for x in np.linspace(0.035, 0.10, 14):  # 3 cm tail
        for y in np.linspace(-0.015, 0.015, 4):
            for z in (0.0, 0.03):
                pts.append([0.5 + x, y, z])
    b = ec.Box(np.array(pts))
    ex = ec.SlotExpert(ec.Config(), [], R_OFF, (0, 1, 0))
    ex.state = ec.State(np.zeros(3), np.eye(3), 0.0, {}, 0.0)
    ex.cmd_rbase = np.diag([1.0, -1.0, -1.0])
    tcp, _, width = ex.grasp_pose(b, 0, 'lizard_figurine')
    assert tcp[0] > 0.53 and width < 0.04, (tcp, width)
    print(f'  wide toy grasped by its tail ({width * 1000:.0f} mm): OK')


if __name__ == '__main__':
    test_rim_grasp_mug()
    test_narrow_part_of_wide_toy()
    test_topdown_closing_axis()
    test_box_axes_and_thin_grasp_height()
    test_plan_from_subtasks()
    test_curved_banana_section()
    test_two_items_into_bin()
    test_out_of_bin_onto_table()
    test_left_of_reference()
    test_stack_blocks()
    test_wide_object_is_refused()
    print('ALL OFFLINE TESTS PASSED')

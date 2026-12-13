"""Scripted expert for RoboLab tasks: the planning half, pure numpy and free of Isaac, so it can be tested offline.

The expert reads the task's own subtask list (what goes where), the true object boxes from the simulator, and the
gripper pose, and drives the gripper with top-down grasps through Cartesian waypoints:

    safe height -> above object -> descend -> close -> lift (check the object rose) -> safe height
    -> above destination -> descend -> open -> back up

Frames: positions are env-local (the frame the harness reports ``eef_pos`` and object poses in), rotations world.
``eef`` is RoboLab's ``eef_frame`` = the Robotiq ``base_link`` rotated by ``EEF_OFFSET_ROT``. The fingertips lie along
the base_link's +z axis; the TCP (grasp point between the pads) is ``tcp_depth`` along it.

v3 (11 Dec): expert_code_v2 plus the five fix branches fix_spatial, fix_multi, fix_shelf, fix_objects, fix_tools,
each behind its own Config switches (see MERGE_NOTES.md for the precedence orders and the switch list; with every
switch off the command stream equals v2's).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np

# ---------------------------------------------------------------- rotations (quaternions are w, x, y, z)


def quat_to_mat(q: Any) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def mat_to_quat(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=float)
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def slerp_mat(r0: np.ndarray, r1: np.ndarray, s: float) -> np.ndarray:
    q0, q1 = mat_to_quat(r0), mat_to_quat(r1)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
    else:
        th = math.acos(min(1.0, d))
        q = (math.sin((1 - s) * th) * q0 + math.sin(s * th) * q1) / math.sin(th)
    return quat_to_mat(q / np.linalg.norm(q))


def rot_angle(r0: np.ndarray, r1: np.ndarray) -> float:
    c = (np.trace(r0.T @ r1) - 1.0) / 2.0
    return math.acos(max(-1.0, min(1.0, c)))


# ---------------------------------------------------------------- object boxes


class Box:
    """An object's shape as points (env-local): its mesh vertices posed each step, or 8 box corners as a fallback.

    RoboLab's own boxes are inflated for rotated or curved objects (a banana came out 11-20 cm wide), so grasps are
    planned from the points: the cross-section through the middle of the object's long axis.
    """

    def __init__(self, points, centroid=None):
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        self.points = p
        lo, hi = p.min(axis=0), p.max(axis=0)
        self.center = (lo + hi) / 2.0
        # the point RoboLab's in-container check tests (hull-vertex centroid); bbox middle when unknown
        self.centroid = self.center.copy() if centroid is None else np.asarray(centroid, dtype=float).reshape(3)
        self.top = float(hi[2])
        self.bottom = float(lo[2])
        xy = p[:, :2]
        self.xy_mean = xy.mean(axis=0)
        d = xy - self.xy_mean
        cov = d.T @ d / max(1, len(d) - 1)
        w, v = np.linalg.eigh(cov)
        self.long = np.array([v[0, 1], v[1, 1], 0.0])
        self.short = np.array([v[0, 0], v[1, 0], 0.0])
        self.t = d @ self.long[:2]
        self.s = d @ self.short[:2]
        self.up = None  # the object's own +z axis in world (set by the driver from the pose); None for bbox corners
        # the object's root position (what RoboLab's left/right/behind/in-front predicates compare); None if unknown
        self.origin = None
        self.com = None  # the physics centre of mass, env-local (set by the driver when PhysX reports it); None if unknown

    @staticmethod
    def from_corners(corners) -> 'Box':
        return Box(corners)

    @property
    def height(self) -> float:
        return self.top - self.bottom

    def horizontal_axes(self) -> list[tuple[np.ndarray, float]]:
        """(direction, extent) of the two horizontal principal axes, narrow first."""
        return [(self.short.copy(), float(np.ptp(self.s))), (self.long.copy(), float(np.ptp(self.t)))]

    def hull_chord(self, t0: float):
        """(s min, s max) of the outline's convex hull across the long axis at ``t0``; None if t0 is off the hull."""
        p = sorted(set(zip(np.round(self.t, 5).tolist(), np.round(self.s, 5).tolist())))
        if len(p) < 3:
            return None

        def half_hull(seq):
            h = []
            for q in seq:
                while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0:
                    h.pop()
                h.append(q)
            return h[:-1]

        hull = half_hull(p) + half_hull(p[::-1])
        ss = []
        for (ta, sa), (tb, sb) in zip(hull, hull[1:] + hull[:1]):
            if min(ta, tb) <= t0 <= max(ta, tb):
                ss.extend([sa, sb] if tb == ta else [sa + (sb - sa) * (t0 - ta) / (tb - ta)])
        return (min(ss), max(ss)) if ss else None

    def slab_middle(self):
        """For a flat, rectangle-outlined mesh whose vertices bunch at the ends (a smartphone: its flat faces have no
        inner vertices, the vertex median sat 3 cm from one end and the section there was 4.2 cm of a 7.6 cm phone,
        off-centre): the middle of the long extent; None for every other object (their grasps stay as they were)."""
        if not hasattr(self, '_slab'):
            self._slab = None
            lo, hi = float(self.t.min()), float(self.t.max())
            mid, width = (lo + hi) / 2.0, float(np.ptp(self.s))
            if abs(float(np.median(self.t)) - mid) > 0.1 * (hi - lo) and width > 0:
                chords = [self.hull_chord(mid + f * (hi - lo)) for f in (-0.25, 0.0, 0.25)]
                if all(c is not None and c[1] - c[0] > 0.9 * width for c in chords):
                    self._slab = mid
        return self._slab

    def section(self, offset: float = 0.0, half: float = 0.012):
        """The cross-section across the long axis at ``offset`` from its middle: (centre xy, closing direction,
        width, top z, bottom z), or None when no points lie there."""
        slab = self.slab_middle()
        if slab is not None:
            t0 = slab + offset
            ch = self.hull_chord(t0)
            if ch is not None:
                xy = self.xy_mean + self.long[:2] * t0 + self.short[:2] * (ch[0] + ch[1]) / 2.0
                return xy, self.short.copy(), ch[1] - ch[0], self.top, self.bottom
        t0 = float(np.median(self.t)) + offset
        for h in (half, 2.5 * half):
            sel = np.abs(self.t - t0) < h
            if sel.sum() >= 4:
                break
        else:
            sel = np.ones(len(self.t), dtype=bool)  # a few corners only: the whole object is the section
        smin, smax = float(self.s[sel].min()), float(self.s[sel].max())
        xy = self.xy_mean + self.long[:2] * t0 + self.short[:2] * (smin + smax) / 2.0
        z = self.points[sel, 2]
        return xy, self.short.copy(), smax - smin, float(z.max()), float(z.min())

    def narrowest_section(self, max_width: float, step: float = 0.01):
        """For an object too wide at its middle (a toy animal): the section along the long axis that fits the
        gripper, nearest the middle; None when no section fits."""
        t_mid = float(np.median(self.t))
        lo, hi = float(self.t.min()) - t_mid, float(self.t.max()) - t_mid
        best = None
        for off in np.arange(lo + 0.015, hi - 0.015 + 1e-9, step):
            sec = self.section(float(off))
            if sec is None or sec[2] > max_width or sec[2] < 0.01:
                continue
            a, b = self.section(float(off) - 0.008, 0.004), self.section(float(off) + 0.008, 0.004)
            if a is None or b is None or abs(a[2] - b[2]) > 0.008:
                continue  # sides not parallel (the round end of a mug or ball): the fingers would slip off
            if best is None or abs(off) < abs(best[0]):
                best = (float(off), sec)
        return None if best is None else best[1]

    def toy_section(self, max_open: float, pad_half: float = 0.015, margin: float = 0.006, step: float = 0.005,
                    z_bin: float = 0.005):
        """For a figurine lying on the table (AnimalsInBin's lying T-rex, 0.24 x 0.12 x 0.10 m posed, 0.5 kg): the
        cross-section along the long axis nearest the vertex mean (its mass) whose whole finger-pad footprint
        (+-``pad_half`` along the axis) fits ``max_open - margin`` and has parallel sides, so no part of the wide
        hip/body sits under the pads. Also returns the height of the section's widest band (its equator): the
        section is a low dome (lying T-rex's front torso: 5.7 cm wide at 1.5-3 cm, 3 cm at 4.5 cm, a 2 cm ridge up to 6.6 cm),
        so the bbox mid-height the generic grasp uses (3.8 cm) puts the pads on the upper slope. Returns
        ((centre xy, closing direction, width, top z, bottom z), equator z) or None."""
        t_ref = float(np.mean(self.t))
        lo, hi = float(self.t.min()), float(self.t.max())
        best = None
        for t0 in np.arange(lo + pad_half, hi - pad_half + 1e-9, step):
            sel = np.abs(self.t - t0) < 0.004
            if sel.sum() < 4:
                continue
            w = float(np.ptp(self.s[sel]))
            fp = float(np.ptp(self.s[np.abs(self.t - t0) < pad_half]))
            if w < 0.015 or fp > max_open - margin:
                continue
            a, b = np.abs(self.t - (t0 - 0.008)) < 0.004, np.abs(self.t - (t0 + 0.008)) < 0.004
            if a.sum() < 3 or b.sum() < 3 or abs(float(np.ptp(self.s[a])) - float(np.ptp(self.s[b]))) > 0.008:
                continue  # sides not parallel: the pads would slide along a taper
            if best is None or abs(t0 - t_ref) < abs(best - t_ref):
                best = float(t0)
        if best is None:
            return None
        win = np.abs(self.t - best) < pad_half * 0.75  # what the pads actually touch (2F-85 pad ~2.2 cm wide)
        sel = np.abs(self.t - best) < 0.004
        smin, smax = float(self.s[win].min()), float(self.s[win].max())
        xy = self.xy_mean + self.long[:2] * best + self.short[:2] * (smin + smax) / 2.0
        z = self.points[win, 2]
        bands = []
        for z0 in np.arange(float(z.min()), float(z.max()), z_bin):
            m = (z >= z0) & (z < z0 + z_bin)
            if m.sum() >= 3:
                bands.append((float(np.ptp(self.s[win][m])), z0 + z_bin / 2.0))
        wmax = max(bw for bw, _ in bands) if bands else 0.0
        z_eq = float(np.mean([bz for bw, bz in bands if bw >= wmax - 0.005])) if bands else (float(z.max()) + float(z.min())) / 2.0
        zs = self.points[sel, 2]
        return (xy, self.short.copy(), smax - smin, float(zs.max()), float(zs.min())), z_eq

    def end_section(self, axis, max_open: float, half: float = 0.01, step: float = 0.004):
        """For a hollow object lying on its side (a tipped mug): scan cross-sections across the horizontal ``axis``
        (the object's tipped +z) with a finger-pad window of +-``half``, keep those that fit ``max_open`` and take the
        one deepest onto the body (a mug's rounded base end is ~7.5 cm across while its body is 9.1 cm). Returns
        (centre xy, closing direction, width, top z, bottom z) like ``section``, or None."""
        a = np.array([axis[0], axis[1], 0.0], dtype=float)
        if np.linalg.norm(a) < 1e-6:
            return None
        a /= np.linalg.norm(a)
        n = np.array([-a[1], a[0], 0.0])
        d = self.points[:, :2] - self.xy_mean
        t, s = d @ a[:2], d @ n[:2]
        lo, hi = float(t.min()), float(t.max())
        best = None
        for t0 in np.arange(lo + half, hi - half + 1e-9, step):
            sel = np.abs(t - t0) < half
            if sel.sum() < 8:
                continue
            w = float(np.ptp(s[sel]))
            if w > max_open or w < 0.02:
                continue
            depth = min(t0 - lo, hi - t0)
            if best is None or depth > best[0]:
                best = (depth, float(t0), sel, w)
        if best is None:
            return None
        _, t0, sel, w = best
        smid = (float(s[sel].min()) + float(s[sel].max())) / 2.0
        xy = self.xy_mean + a[:2] * t0 + n[:2] * smid
        z = self.points[sel, 2]
        return xy, n, w, float(z.max()), float(z.min())

    def stem(self, max_w: float = 0.03, min_h: float = 0.012, step: float = 0.002):
        """A narrow protrusion on top (a pumpkin's stalk: pumpkinsmall 1 cm wide over its top 2 cm, pumpkinlarge
        0.6-0.9 cm over 2.5 cm): (centre xy, closing direction, width, base z, top z), where every point above base z
        lies within ``max_w`` and base z is at least ``min_h`` below the top; None if the top is not that narrow."""
        z = self.points[:, 2]
        if self.height < 3 * min_h:
            return None
        base, z0 = None, self.top - min_h
        while z0 > self.bottom + 0.4 * self.height:
            sel = z >= z0
            if sel.sum() < 6 or max(float(np.ptp(self.t[sel])), float(np.ptp(self.s[sel]))) > max_w:
                break
            base, z0 = z0, z0 - step
        if base is None:
            return None
        p = self.points[z >= base, :2]
        d = p - p.mean(axis=0)
        _, v = np.linalg.eigh(d.T @ d / max(1, len(d) - 1))
        n = np.array([v[0, 0], v[1, 0], 0.0])  # the stalk's narrow direction
        w = float(np.ptp(d @ n[:2]))
        return (p.min(axis=0) + p.max(axis=0)) / 2.0, n, w, float(base), self.top

    def chord_sections(self, max_w: float, min_w: float = 0.02, step: float = 0.004, half: float = 0.012,
                       overlap: float = 0.018):
        """For a low round object wider than the gripper everywhere through its middle (a bagel, 9.5-11 cm): the
        cross-sections across the long axis nearest the middle whose finger-pad window (+-``half``) fits ``max_w``,
        with at least ``overlap`` of pad on the object; [(offset, section)] at the first offset that fits (both
        sides when both fit), [] if none. Sides need not be parallel (narrowest_section's rule rejects any round
        outline)."""
        t_mid = float(np.median(self.t))
        lo, hi = float(self.t.min()) - t_mid, float(self.t.max()) - t_mid
        for off in np.arange(step, max(-lo, hi) + 1e-9, step):
            found = []
            for o in (float(off), -float(off)):
                if (o > 0 and hi - (o - half) < overlap) or (o < 0 and (o + half) - lo < overlap):
                    continue
                sec = self.section(o, half)
                if sec is not None and min_w <= sec[2] <= max_w:
                    found.append((o, sec))
            if found:
                return found
        return []

    def lidded(self, ratio: float = 0.4, off: float = 0.3) -> bool:
        """True when the top of a vessel is a small knob over the middle of the body (a lidded coffee pot: knob
        1.4-1.8 cm across on a 8.6 cm body) rather than an open rim ring (mug/bowl rims span the body; a mug's
        handle top, if highest, sits off to the side: the knob must lie within ``off`` x body width of the middle;
        the mid-height band includes handle and spout, so its box middle is only roughly the body axis)."""
        rim = self.rim()
        if rim is None:
            return False
        centre, dirs = rim
        body = min(e for _, e in self.horizontal_axes())
        zm = (self.top + self.bottom) / 2.0
        band = self.points[np.abs(self.points[:, 2] - zm) < 0.01, :2]
        if len(band) < 8 or body <= 0:
            return False
        body_c = (band.min(axis=0) + band.max(axis=0)) / 2.0
        return 2.0 * max(r for _, r in dirs) < ratio * body and float(np.linalg.norm(centre - body_c)) < off * body

    def rim(self, n_dirs: int = 24, band: float = 0.012):
        """The rim of a hollow object: (centre xy, [(direction, outer radius)]) from the points near the top."""
        ring = self.points[self.points[:, 2] > self.top - band]
        if len(ring) < 8:
            return None
        c = (ring[:, :2].min(axis=0) + ring[:, :2].max(axis=0)) / 2.0
        d = ring[:, :2] - c
        ang = np.arctan2(d[:, 1], d[:, 0])
        r = np.linalg.norm(d, axis=1)
        out = []
        for k in range(n_dirs):
            a = 2 * np.pi * k / n_dirs
            diff = np.abs((ang - a + np.pi) % (2 * np.pi) - np.pi)
            sel = diff < np.pi / n_dirs * 1.5
            if sel.sum() == 0:
                continue
            out.append((np.array([np.cos(a), np.sin(a), 0.0]), float(r[sel].max())))
        return (c, out) if out else None

    def across_long(self):
        """For a short object: close along the long axis through the middle."""
        tmin, tmax = float(self.t.min()), float(self.t.max())
        smid = float(np.median(self.s))
        xy = self.xy_mean + self.long[:2] * (tmin + tmax) / 2.0 + self.short[:2] * smid
        return xy, self.long.copy(), tmax - tmin, self.top, self.bottom


# ---------------------------------------------------------------- task plan

# Final condition of a chain -> what the expert does with the chain's object.
PLACE_IN = {'object_in_container': 'container'}
PLACE_ON = {'object_on_top': 'reference_object', 'object_on_center': 'reference_object'}
LIFT = {'object_grabbed', 'object_picked_up', 'object_above'}
# RoboLab's robot frame (robot base at the env origin facing +x): left = +y, right = -y,
# behind = +x (farther from the robot), in front = -x (closer to the robot).
RELATIVE = {'object_left_of': (0.0, 1.0), 'object_right_of': (0.0, -1.0),
            'object_behind': (1.0, 0.0), 'object_in_front_of': (-1.0, 0.0)}
TABLE_NAMES = {'table'}
BOOKKEEPING = {'object_dropped', 'object_grabbed', 'object_picked_up'}
# fix2_reset: "centre of the table" (WhiteMugInCenterOfTable: object_on_center(mug, table, tolerance=0.05), RoboLab's
# center_of = the object's OBB centre within tolerance of the table's OBB centre in x and y). With the table as the
# reference these became a 'table' goal (any free spot) in v3; Config.table_center_goal makes them a 'center' goal.
CENTER = {'object_on_center', 'object_center_of'}


@dataclass
class Goal:
    obj: str
    kind: str  # 'place' (into/onto dest), 'table' (free spot on the table, off dest), 'rel' (beside dest), 'lift',
    # 'center' (the table's centre; fix2_reset, Config.table_center_goal)
    dest: str | None = None
    direction: tuple | None = None  # for 'rel'
    pred: str | None = None  # the RoboLab condition behind a 'place' goal (object_in_container / object_on_top ...)
    mode: str | None = None  # 'in' (object_in_container) / 'on' (object_on_top): a per-object place condition
    # fix2_stack: every object of an order-agnostic ``stacked`` chain (order None); only read with Config.stack_tower
    stack: tuple | None = None


@dataclass
class Stage:
    goals: list[Goal]
    logical: str = 'all'
    k: int | None = None


def describe_condition(fn: Any) -> tuple[str, dict]:
    """(function name, keyword arguments) of a RoboLab condition, through partials and decorator wrappers."""
    kw: dict = {}
    f = fn
    for _ in range(6):
        if hasattr(f, 'func') and hasattr(f, 'keywords'):  # functools.partial
            kw = {**(f.keywords or {}), **kw}
            f = f.func
        elif hasattr(f, '__wrapped__'):
            f = f.__wrapped__
        else:
            break
    return getattr(f, '__name__', str(f)), kw


def plan_from_subtasks(subtasks: Any, table_center: bool | None = None) -> tuple[list[Stage], list[str]]:
    """Stages of goals from a task's ``subtasks``; and the reasons for chains the expert cannot do.
    ``table_center`` (fix2_reset; None = Config.table_center_goal): object_on_center / object_center_of with the table
    as the reference becomes a 'center' goal instead of a 'table' goal (any free spot)."""
    if table_center is None:
        table_center = Config.table_center_goal
    stages, unsupported = [], []
    for st in subtasks or []:
        goals = []
        conditions = getattr(st, 'conditions', {}) or {}
        for group, chain in conditions.items():
            if not chain:
                continue
            # The goal is the last condition that is not bookkeeping (benchmark chains often end with object_dropped).
            described = [describe_condition(c[0] if isinstance(c, tuple) else c) for c in chain]
            meaningful = [d for d in described if d[0] not in BOOKKEEPING]
            if not meaningful and all(d[0] == 'object_dropped' for d in described):
                continue  # a bookkeeping-only group (a flat condition list splits into one group per condition)
            name, kw = meaningful[-1] if meaningful else described[-1]
            obj = kw.get('object', group)
            objs = list(obj) if isinstance(obj, (list, tuple)) else [obj]
            if name == 'stacked':  # objects bottom -> top unless order says otherwise
                seq = list(kw.get('objects') or [])
                if kw.get('order') == 'top_to_bottom':
                    seq = seq[::-1]
                agnostic = kw.get('order') in (None, 'None')  # RoboLab sorts these by height: any tower counts
                goals.extend(Goal(top, 'place', base, stack=tuple(seq) if agnostic else None)
                             for base, top in zip(seq, seq[1:]))
                continue
            for o in objs:
                if name in PLACE_IN:
                    goals.append(Goal(o, 'place', kw.get(PLACE_IN[name]), pred=name, mode='in'))
                elif table_center and name in CENTER and kw.get('reference_object') in TABLE_NAMES:
                    goals.append(Goal(o, 'center', kw.get('reference_object'), pred=name))
                elif name in PLACE_ON:
                    ref = kw.get(PLACE_ON[name])
                    goals.append(Goal(o, 'table', None) if ref in TABLE_NAMES else Goal(o, 'place', ref, pred=name, mode='on'))
                elif name == 'object_outside_of':
                    goals.append(Goal(o, 'table', kw.get('container')))
                elif name in RELATIVE:
                    d = RELATIVE[name]
                    if kw.get('mirrored'):
                        d = (-d[0], -d[1])
                    goals.append(Goal(o, 'rel', kw.get('reference_object'), d))
                elif name in LIFT:
                    goals.append(Goal(o, 'lift'))
                else:
                    unsupported.append(name)
                    break
        real = {g.obj for g in goals if g.kind != 'lift'}
        seen, kept = set(), []
        for g in goals:
            key = (g.obj, g.kind, g.dest)
            if (g.kind == 'lift' and g.obj in real) or key in seen:
                continue  # a flat condition list puts object_grabbed in a group of its own: not a goal
            seen.add(key)
            kept.append(g)
        goals = kept
        if goals:
            stages.append(Stage(goals, getattr(st, 'logical', 'all') or 'all', getattr(st, 'K', None)))
    return stages, unsupported


def inside_footprint(p, box: 'Box', tol: float = 0.0) -> bool:
    """Whether point ``p`` lies inside ``box``'s horizontal outline (its principal-axis rectangle, ``tol`` slack) and
    below its top plus one box height (RoboLab's open-top slack): a rough in-container test."""
    p = np.asarray(p, dtype=float)
    d = p[:2] - box.xy_mean
    t, s = float(d @ box.long[:2]), float(d @ box.short[:2])
    return (box.t.min() - tol <= t <= box.t.max() + tol and box.s.min() - tol <= s <= box.s.max() + tol
            and box.bottom - tol <= p[2] <= box.top + box.height)


def reset_goal_done(goal: 'Goal', done_groups, boxes: dict):
    """fix2_reset: is ``goal`` already satisfied in the reset scene? True / False / None (cannot tell).
    - into a container / onto a surface (per-object chains of pick_and_place / pick_and_place_on_surface): RoboLab's
      chain progress for the object; for 'in' the centroid must also lie in the container (a chain that ends with
      object_dropped is marked done at reset by RoboLab's forward scan, see FIX_NOTES).
    - out of a container ('table' goal with a container): geometry only (BananasOutOfBin's chain
      grabbed -> outside_of -> dropped is fully 'done' at the first step while both bananas lie in the bin).
    - anything else: None."""
    ob, db = boxes.get(goal.obj), boxes.get(goal.dest) if goal.dest else None
    if goal.kind == 'place' and goal.mode in ('in', 'on'):
        if done_groups is None:
            return None
        done = goal.obj in done_groups
        if done and goal.mode == 'in' and ob is not None and db is not None and not inside_footprint(ob.centroid, db, 0.01):
            return False
        return done
    if goal.kind == 'table' and goal.dest and goal.dest not in TABLE_NAMES:
        if ob is None or db is None:
            return None
        return not inside_footprint(ob.centroid, db, 0.01)
    return None


def stage_need(stage: 'Stage') -> int:
    return len(stage.goals) if stage.logical == 'all' else (1 if stage.logical == 'any' else (stage.k or 1))


def reset_split(stages: list, done_groups, boxes: dict):
    """fix2_reset: (satisfied objects, objects still to do, why not) for a scene whose goal shows progress at reset.
    ``why`` is '' when the split is usable: a one-stage plan whose every goal could be judged. The caller skips the
    scene when ``why`` is set or nothing is left to do (or enough goals already hold for the stage's logical)."""
    if len(stages) != 1:
        return set(), [], 'multi-stage plan'
    sat, todo = set(), []
    for g in stages[0].goals:
        d = reset_goal_done(g, done_groups, boxes)
        if d is None:
            return set(), [], f'cannot judge {g.kind} goal for {g.obj}'
        if d:
            sat.add(g.obj)
        else:
            todo.append(g.obj)
    if not todo:
        return sat, todo, 'every goal already holds'
    if len(sat) >= stage_need(stages[0]):
        return sat, todo, 'enough goals already hold'
    return sat, todo, ''


# ---------------------------------------------------------------- the expert


@dataclass
class Config:
    dt: float = 1.0 / 15.0
    tcp_depth: float = 0.145  # base_link -> point between the pads (Robotiq 2F-85 fingertip is 0.1628)
    tip_length: float = 0.1628
    tip_clear: float = 0.003  # fingertips stay this far above the table
    thin_h: float = 0.015  # an object lower than this (a phone lying flat, 1.1 cm) is grasped with the tips at...
    thin_tip_clear: float = 0.0  # ...this clearance: the arm sags ~3 mm, so the tips end ~3 mm above the table
    finger_reach: float = 0.045  # how far below the palm a grasp may reach: grasp tall objects near the top
    max_open: float = 0.082  # widest object edge the gripper can close across
    speed_fast: float = 0.30  # m/s
    speed_slow: float = 0.10  # m/s for the last approach and the lift
    rot_speed: float = 1.5  # rad/s
    approach_h: float = 0.10
    lift_h: float = 0.15
    transit_margin: float = 0.07
    transit_min: float = 0.25  # transit at least this high above the table
    transit_max: float = 0.50
    release_h: float = 0.03  # object bottom this far above the destination's top when released
    grip_max_steps: int = 40  # 2.7 s at 15 Hz
    settle_tol: float = 0.004
    settle_max: int = 25
    retries: int = 2
    grasp_rise: float = 0.03  # a grasp counts when the object rose this much
    place_area: float = 0.6  # fraction of the destination's footprint used to spread items away from others
    ws_x: tuple = (0.25, 0.75)  # candidate table area for free spots (env-local, robot base at the origin)
    ws_y: tuple = (-0.50, 0.50)
    ws_r: tuple = (0.33, 0.72)  # ...kept only inside this reach annulus around the robot base (IK reaches top-down)
    end_hold_steps: int = 15  # after the plan: hold 1 s so RoboLab's success check can fire, then end the episode
    clearance: float = 0.03
    # Fallback for left/right/behind/in-front when free_spot() finds nothing. RoboLab's predicate only checks that the
    # object's origin lies within 45 degrees of the direction from the reference's origin (robot frame, no clearance,
    # no level check with require_gripper_detached), so: oriented footprints instead of circles, a wider cone, the
    # Panda's longer top-down reach (~0.80 m at full stretch), and as a last resort resting on a flat reference's far rim.
    rel_r: tuple = (0.29, 0.77)
    rel_cone: float = 0.8  # across <= rel_cone * along (38.7 degrees; RoboLab allows 45)
    rel_clearance: float = 0.015
    rel_flat: float = 0.04  # a reference at most this tall may be overlapped (plates, trays, boards)
    # Last resort: turn the held object about the vertical so its long side lies across the wanted direction (a marker
    # held pointing at a mug that sits 6-14 cm from the table edge needs ~0.14 m of room, turned only ~0.09 m); its
    # turned footprint must lie on the table top with rel_edge to spare.
    rel_turn: bool = True
    rel_edge: float = 0.005
    rel_wrist_max: float = 100.0  # degrees the turned hand may be from the home wrist
    # Wide hollow objects (mugs, bowls, pots) are grasped by the rim wall: fingers closing radially across the wall.
    hollow_words: tuple = ('mug', 'cup', 'bowl', 'pot', 'pan', 'basket', 'glass', 'jar', 'bucket')
    rim_depth: float = 0.015  # TCP this far below the rim
    rim_wall: float = 0.008  # the grasp aims this far inside the outer rim (half a typical wall plus margin)
    # A hollow object lying on its side (WhiteMugs/DishesInBin: mug_01 starts tipped ~80 deg) has no rim facing up:
    # grasp it across its narrow (base) end instead. Only used when the object's +z tilts more than tipped_deg.
    tipped_grasp: bool = True
    tipped_deg: float = 45.0
    tipped_margin: float = 0.004  # prefer a section this much narrower than max_open (falls back to max_open)
    # Long utensils (ladles, serving spoons): the vertex median sits on the dense bowl, whose curved edge slips out
    # during the carry; grasp the handle at its narrow neck next to the bowl instead (near the centre of mass).
    # Heavy rim-held bowls (serving_bowl, density 2700) pivot about the pinch and drop: pinch deeper, lift and carry slow.
    heavy_words: tuple = ('serving',)
    rim_depth_heavy: float = 0.025
    speed_rim_carry: float = 0.10  # m/s for every move while a rim-held object is in the hand (fast is 0.30)
    speed_rim_lift: float = 0.05
    # Blocked descent: the open fingers land on a neighbour (banana pile, raisin-box wall) and the TCP stops short.
    # Then don't close; back up and jump straight to the attempt-2 poses (across / off-middle) instead of 1 cm lower.
    blocked_dist: float = 0.025  # pilot logs: catches 44 of 170 failed grasps, cuts 3 of 203 good ones short
    long_obj: float = 0.22
    handle_w: float = 0.04
    # Figurines (AnimalsInBin's lying lizards, 0.5 kg): the generic path closed at the bbox mid-height of a dome-shaped
    # chest section (pads above its equator: 1/8 first grasps lifted, 6/8 of the same section 1 cm lower did), and the
    # merged long_obj/handle branch sent them to the 3 cm tail 6-7 cm from the mass. Instead: the section nearest the
    # mass whose pad footprint clears the hip, with the TCP at the section's widest band. Off: --cfg '{"toy_grasp": false}'.
    toy_grasp: bool = True
    toy_words: tuple = ('figurine',)
    toy_pad_half: float = 0.015  # pad half-width (~1.1 cm) + TCP error: no wider part may lie this close along the axis
    toy_margin: float = 0.006  # footprint at least this much narrower than max_open
    # object_in_container on a container lying on its side (Butter/MustardAboveRaisin: the raisin box's +z points
    # along world +x). RoboLab's check drops the hull faces facing local +z, so "inside" is the box's cross-section
    # swept sideways out of its +z end, NOT the space above it: an object resting on top (centroid above the box's
    # top) can never count. Instead set the object on the table just past the open end, centred on its cross-section,
    # when its resting centroid fits below the box's top; otherwise the old drop-on-top is kept.
    # Off: --cfg '{"open_side_place": false}'.
    open_side_place: bool = True
    open_side_tilt: float = 0.5  # container +z with a vertical component below this counts as lying on its side
    open_side_gap: float = 0.02  # object kept this far past the open end (room for the finger between them)
    # Left/right/behind/in-front: RoboLab compares the objects' root positions (origins), not their bbox centres
    # (a mug's handle shifts its bbox centre ~1.5 cm). Off: --cfg '{"rel_use_origin": false}'.
    rel_use_origin: bool = True
    rel_origin_max: float = 0.08  # ignore an origin farther than this from the bbox centre (odd asset)
    # rel_spot's on-a-flat-reference pass: the moved object's origin at least this far past the reference's origin
    # along the wanted direction when the default (half the reference's extent) finds no reachable spot
    # (BananaBehindLargePlate: a plate 5 cm farther back left no spot with 0.5 * 0.165 m inside the 0.75 m reach).
    rel_on_ref_along: float = 0.045
    rel_on_ref_relax: bool = True  # (v3: switch for that relaxed pass; fix_spatial had none)
    # ---- multi-object tasks (fix_multi, 11 Dec). Every switch below only acts when a stage puts several objects into /
    # onto the same destination, or when a goal already failed, so single-object tasks keep their exact behaviour.
    # Unreachable: an object that fell off the table (centre below the table top) or lies beyond the arm's top-down
    # reach is skipped at once (CleanUpToys/BlocksInBin: a green_block launched to y=1.5 m by the reset got 3 grasps).
    skip_unreachable: bool = True  # (v3: the skip had no switch in fix_multi)
    reach_max: float = 0.85
    # Verified placement: after a 'place' goal (one stage only), wait up to verify_steps for RoboLab's own progress
    # (gt_state progress flags, else the subtask score) to count the object; not counted -> the goal is retried.
    verify_place: bool = True
    verify_steps: int = 12
    # Second chance: goals that failed (grasp retries used up, lost in transit, placed but not counted) are tried once
    # more at the end of their stage, when at least revisit_min_steps of the episode are left (if the driver says).
    revisit_passes: int = 1
    revisit_min_steps: int = 150
    # v3 merge: hard cap on pick-and-place cycles per goal object over the whole episode (first try + tool re-picks +
    # revisit passes); each cycle itself has 1 + retries grasp attempts. 0 = no cap.
    max_goal_cycles: int = 4
    # Lost in transit: before descending over the destination, an object whose centre sank lost_dz below where it
    # hung right after the lift (and that no longer touches the gripper; lost_dz_blind without contact info) has been
    # dropped: don't "place" air, retry it instead.
    lost_check: bool = True
    lost_dz: float = 0.06
    lost_dz_blind: float = 0.12
    # Several objects to one destination: plan the spot from footprints (mesh outlines in the destination's
    # min-area rectangle), not from circles around centre points: the 2nd carton of RecycleCartonsOnBox was released
    # on top of the 1st (both aimed at the box centre: su=sv=0 with circle radii) and never touched the box.
    multi_place: bool = True
    on_margin: float = 0.03  # object_on_top: centroid at least this far inside the surface's footprint (overhang ok)
    gap_cap: float = 0.04  # a gap this wide to every placed object is enough; then prefer the middle
    multi_turn: bool = True  # no spot without overlap: try the held object turned 90 deg about the vertical

    # Shelves (rack_l04, large_storage_rack, wireshelving_a01; matched by name). Off: --cfg '{"shelf_mode": false}'.
    # PutBowlOnShelfTop: transit was clipped at table+0.50 while rack_l04's top is 0.50, so the hanging bowl hit the
    # rack on the way over. JugsOnShelf: the bulk rack's top (0.77) is out of reach and its open middle deck (0.11) sits
    # under the top deck: place on the highest reachable level through its open front. TakeSpatulaOffShelf: the grasp
    # pose lay under the top wire shelf (descent blocked 0.16 m short): grasp the part that sticks out, slide it out.
    shelf_mode: bool = True
    shelf_words: tuple = ('shelf', 'shelving', 'rack')
    shelf_reach_z: float = 0.55  # highest shelf surface (above the table) placed onto from straight above
    shelf_transit_hi: float = 0.70  # transit cap (above the table) while carrying to / over a shelf
    shelf_hand_clear: float = 0.25  # room needed above the TCP for the hand and wrist under an upper deck
    shelf_edge_margin: float = 0.03  # object footprint this far inside the level's edge
    shelf_stage_gap: float = 0.06  # staging point this far outside the shelf's open front
    shelf_level_cover: float = 0.7  # a z-band is a deck/beam level when its points cover this share of the long axis
    shelf_pull_max: float = 0.25  # longest slide out from under a shelf
    top_band: float = 0.02  # tall object wider than the gripper (utilityjug_a01, 9.6 cm): grasp its cap/neck...
    top_depth: float = 0.012  # ...with the TCP this far below its top (shelf goals only)

    # --- hard single objects (fix_objects, 11 Dec runs). Each is off with its flag; none touches a grasp that the
    # v2 expert already planned except where noted (pumpkins by name, low slabs, long-utensil carry speed).
    # Stalk grasp: pumpkins slid out of an equator pinch (0.6 kg, 4/4 lifts slid 4 cm until the fingertips caught
    # the stalk, then 2/4 swung off in the 0.30 m/s carry); pumpkinlarge (8.9-9.0 cm) is wider than the 2F-85 stroke
    # everywhere but its stalk. Pinch the stalk on purpose (by name), or as a last resort for a round object with
    # no other grasp; carry slowly.
    stem_grasp: bool = True
    stem_words: tuple = ('pumpkin',)
    stem_max_w: float = 0.03  # every point above the stalk base lies within this
    stem_min_h: float = 0.012  # stalk at least this tall
    stem_tip_clear: float = 0.004  # fingertips this far above the stalk base (the shoulder below is wider)
    stem_round: float = 1.25  # generic fallback only for top views rounder than this (axis ratio)
    # Chord grasp: a bagel (9.5-11 cm round, 3 cm high, 0.2 kg, friction 10) is wider than the gripper through its
    # middle; pinch it across a chord off the middle where it fits. Only when no other grasp exists.
    chord_grasp: bool = True
    chord_max_h: float = 0.05
    chord_margin: float = 0.003  # chord at most max_open - this under the whole pad window
    # Lidded vessel: a 'pot' whose top is a knob (coffee_pot: 1.5 kg, body 8.3-8.6 cm, lid knob 1.5 cm) has no rim
    # to pinch; the knob pinch rose 0.000 m in 8/8 tries and the narrow waist is shadowed by the 8.6 cm shoulder.
    # Skip it instead of three futile attempts.
    lid_skip: bool = True
    # Low slab lying flat (frozen_vegetable_block: 6.7 x 9.7 x 2.0 cm box, 1.0 kg): fingertips were 6 mm above the
    # table, the pads held the lower 1.4 cm and the block tipped out at 3 mm of lift (12/12). Tips to the thin-object
    # clearance, let the grip settle, lift slowly.
    slab_grasp: bool = True
    slab_h: float = 0.025
    slab_min_w: float = 0.04  # a slab, not a utensil handle
    slab_close_wait: int = 8
    # Slow lift (speed_rim_lift) and carry (speed_rim_carry) for these grasp kinds: pinches away from the mass swing
    # off in the 0.30 m/s carry (pink spaghetti spoon, 0.3 kg, 0.32 m: 2 of 3 held spoons fell in transit).
    slow_kinds: tuple = ('stem', 'chord', 'slab', 'neck')
    neck_slow_len: float = 0.28  # 'neck' counts only for utensils longer than this (serving spoons, ladles)

    # Tools (drill 1.5 kg, hammers 0.5-0.9 kg, spring clamp; tools_container / tools_picking scenes). Trajectories of the
    # 11 Dec runs: every tool grasp made contact (grip 0.06 on the 7.9 cm clamp section, 0.50 on the drill handle) and
    # then lost the object: the drill handle grasp sits 3.1 cm from the centre of mass and the object pivots about the
    # closing axis until it slips out (PickDrill "succeeds" only because object_picked_up fires mid-pivot, then it falls),
    # the hammers were held 13 cm from their COM (vertex mean is biased to the dense head mesh) and dropped right
    # after the rise check, the clamp section crosses its X-shaped arms (slanted faces: squeezed out, rose 0.000).
    # So for these names: close across parallel faces on a line through the PhysX centre of mass (Box.com), with the
    # open fingers' columns clear of the object and its neighbours; re-check the hold after the lift; carry slower;
    # re-pick once after a drop; line long tools up with the container. Off: --cfg '{"tool_grasp": false}'.
    tool_grasp: bool = True
    tool_words: tuple = ('drill', 'hammer', 'clamp', 'wrench', 'screwdriver', 'plier', 'mallet')
    tool_dirs: int = 24  # closing directions tried (7.5 degree steps)
    tool_max_off: float = 0.06  # closing lines up to this far from the COM (along the pad width)
    tool_pad_half: float = 0.011  # half the finger pad width (2F-85 pad ~2.2 cm)
    tool_finger_half: float = 0.0155  # half the finger width incl. TCP error (finger columns must be clear)
    tool_finger_t: float = 0.014  # finger thickness outside the open pads
    tool_open: float = 0.085  # pad gap when open
    tool_margin: float = 0.006  # grasped width at most max_open - this
    tool_par_tol: float = 0.005  # contact edges of both pad halves within this (no wedge)
    tool_palm: tuple = (0.065, 0.035)  # palm half extents (along closing, across) above the finger reach
    tool_du_w: float = 0.6  # cost weight of the COM offset along the closing direction (across: 1)
    tool_slip_steps: int = 6  # hold this long after the lift, then check the object is still up
    tool_grip_empty: float = 0.95  # grip reading above this: the fingers closed on nothing
    tool_carry_speed: float = 0.15  # m/s while a tool is in the hand (fast is 0.30)
    tool_repick: int = 1  # pick again this often when a tool was lost before the release
    tool_align: bool = True  # turn a long tool to lie along the container (its diagonal if longer than it)

    # --- fix2_reset (12 Dec board runs). Each is off with its flag (all off = v3).
    # Reset preflight: a scene whose goal shows progress at reset was skipped whole (BlackItems/ElectronicsInBin: the
    # keyboard starts in the bin; FruitsOrangesOnPlate: orange_02 starts on the plate). With reset_partial the driver
    # skips only scenes where every goal (or enough for the stage's logical) already holds, and the expert plans the
    # rest (SlotExpert.pre_done). Out-of-container goals are judged by geometry (RoboLab marks BananasOutOfBin's chain
    # done at reset); a slot whose reset score is already 1.0 is then labelled by the success termination.
    reset_partial: bool = True
    # 'centre of the table' goals (object_on_center / object_center_of, reference table): put the object's bbox centre
    # on the table's bbox centre (State.table_center, from the driver), not on any free spot.
    table_center_goal: bool = True
    center_tol: float = 0.03  # a free spot this close to the centre is taken over the exact centre if that is crowded

    # ---- fix2_stack (12 Dec).
    # Order-agnostic towers (Stack3RubiksCube 0/12, score 0.5 every time): its stage 1 ("any 2 stacked") put
    # rubiks_cube_2 on rubiks_cube; stage 2 ("all 3", order None) was split into the fixed pairs (cube_1 on cube),
    # (cube_2 on cube_1), so the expert took cube_2 off the tower again, put it on cube_1 and then could not grasp
    # cube_1 under it (blocked descents until the time-out). With stack_tower, a goal from an order-None ``stacked``
    # chain is resolved against the tower that stands at that moment (from the object poses): chain already in one
    # tower -> done without moving anything; else the next chain object that is not in the tower goes onto its top.
    # Tower members are never picked. Off: --cfg '{"stack_tower": false}'.
    stack_tower: bool = True
    stack_z_tol: float = 0.02  # bottom of the upper object within this of the lower one's top
    stack_xy_frac: float = 0.5  # centres within this share of the narrower footprint side
    # Slipping tall box (FoodPacking3Boxes: sugar_box, 18 cm tall, held 4 cm under its top, slid 1.2-4 cm down in
    # the pads during the lift and fell 11 of 12 times at the start of the 0.30 m/s carry). An object that rose
    # slip_slow_dz less than the hand during the lift is carried at speed_rim_carry. Off: '{"slip_slow": false}'.
    slip_slow: bool = True
    slip_slow_dz: float = 0.008

    # ---- fix2_tools (12 Dec runs). Each is off with its flag; all off = v3.
    # Finger columns clear of neighbours for tall standing objects (CookingPickPastaTool: the pink spaghetti spoon
    # leans in a utensil holder next to the wooden spoons; the first descent landed the open fingers on their heads,
    # 4.1 cm short with the hand tipped 0.08, in 12/12 slots). For a generic/neck grasp of an object at least
    # finger_clear_min_h tall, when neighbour points stand in the open fingers' columns above the fingertips, turn
    # the closing direction (tool_candidates' search, anchored on the planned grasp point) to a clear one.
    finger_clear: bool = True
    finger_clear_min_h: float = 0.15
    finger_clear_pts: int = 3  # this many neighbour points in the columns count as blocked
    finger_clear_shift: float = 0.03  # the new grasp point at most this far from the planned one
    # Insert a tall object into a deep narrow container (utensil holder) before letting go, instead of releasing it
    # release_h above the rim: the spoon fell 22 cm into storage_box_01 and leaned out (hull centroid at the wall,
    # 'placed but not counted' in 7 of 12 slots). Lower until its bottom is insert_gap above the container's
    # bottom, but keep the fingertips insert_hand_clear above the rim (or above what sticks out there).
    deep_insert: bool = True
    insert_min_depth: float = 0.10  # container at least this deep
    insert_max_w: float = 0.20  # ... and at most this wide (a holder, not a bin)
    insert_gap: float = 0.02
    insert_hand_clear: float = 0.02
    # Tool retries near the COM (ToolOrganizationBoth 6/12, 12 Dec logs, every tool grasp of board_v3 + fixtest_v3):
    # red_hammer lifted 12/32 within 1 cm of the COM, 1/16 at 1-2 cm, 2/24 beyond; husky_hammer 17/20 within 2 cm,
    # 0/10 beyond. v3's retries walk down the candidate list (the attempt-th distinct candidate), i.e. ever farther
    # from the COM. With tool_com_max > 0 only candidates within it are used (the planner re-runs on the moved tool
    # every try); fewer distinct ones than attempts: cycle through them. None within it: the v3 list. 0 = off.
    tool_com_max: float = 0.015



def episode_label(score: float, term_success: bool, term_fn: str, last_phase: str, steps: int, trust_term: bool,
                  min_steps: int, trust_fns=('object_in_container', 'object_outside_of_and_on_surface', 'object_on_top'),
                  by_term: bool = False):
    """fix2_tools, the driver's episode label: (success, label). label 'score' (subtask score >= 0.999, the v3 rule),
    'term' (trust_term: RoboLab froze the slot with success, its termination is a placement predicate and the expert
    had just released the object or finished its plan, but the subtask score reads < 1), 'trivial' (a success in
    fewer than min_steps control steps: nothing was demonstrated), '' (failure).
    v4, ``by_term`` (fix2_reset, Config.reset_partial): the subtask score was already 1.0 at reset, so it says nothing;
    success is RoboLab's success termination alone (label 'term'), independent of trust_term; min_steps still applies."""
    if by_term:
        ok = bool(term_success)
        label = 'term' if ok else ''
    else:
        ok = score >= 0.999
        label = 'score' if ok else ''
    if not by_term and not ok and trust_term and term_success and term_fn in trust_fns \
            and (last_phase.endswith(':open') or last_phase.startswith(('verify', 'hold'))):
        ok, label = True, 'term'
    if ok and min_steps and steps < min_steps:
        ok, label = False, 'trivial'
    return ok, label


class EpisodeOver(Exception):
    """The harness ended the episode (success, time-out or fault)."""


@dataclass
class State:
    """What the expert sees each step (filled by the driver)."""

    eef_pos: np.ndarray
    eef_rot: np.ndarray
    grip: float
    boxes: dict[str, Box]
    table_z: float
    done: bool = False
    # optional, from RoboLab's privileged observation (None when the driver does not provide them)
    progress: float | None = None  # subtask score [0, 1]
    progress_groups: set | None = None  # chain groups RoboLab tracks in the current subtask (object names for
    # pick_and_place / pick_and_place_on_surface)
    done_objs: set | None = None  # chain groups (objects) whose every condition RoboLab counts as done
    contact: set | None = None  # objects touching the gripper
    steps_left: int | None = None  # control steps until the episode times out
    table_center: np.ndarray | None = None  # fix2_reset: the table's bbox centre (env-local xy[z]); None if unknown


@dataclass
class Command:
    eef_pos: np.ndarray  # eef_frame target, env-local
    eef_rot: np.ndarray  # eef_frame target rotation, world
    grip: float  # 0 open, 1 closed
    phase: str = ''


class SlotExpert:
    """One scene clone's expert. ``run()`` is a generator: send it the new State after each step, it yields Commands."""

    def __init__(self, cfg: Config, stages: list[Stage], r_off: np.ndarray, closing_local: np.ndarray, rng=None):
        self.cfg = cfg
        self.stages = stages
        self.r_off = r_off  # eef_frame = base_link * r_off
        c = np.asarray(closing_local, dtype=float).copy()
        c[2] = 0.0
        self.closing_local = c / (np.linalg.norm(c) or 1.0)  # finger closing direction in base_link coordinates
        self.rng = rng or np.random.default_rng(0)
        self.state: State | None = None
        self.cmd_tcp: np.ndarray | None = None
        self.cmd_rbase: np.ndarray | None = None
        self.grip = 0.0
        self.held: str | None = None
        self.placed: dict[str, int] = {}
        self.log: list[str] = []
        self.picks_ok = 0
        self.picks_failed = 0
        # fix_multi
        self.counted_objs: set = set()  # latched gt progress: objects RoboLab has counted as done
        self.tracked_objs: set = set()  # chain groups seen in the gt progress
        self.hopeless: set = set()  # objects not worth a second try (unreachable, wider than the gripper)
        self.held_dz: float | None = None  # object centre z - TCP z right after a successful lift
        self.goals_done: set = set()
        # fix_shelf
        self.shelf_goal = False  # the current goal places onto a shelf (slow carry, top grasp allowed)
        # fix_objects
        self.held_rim = False
        self.held_slow = False  # held by a grasp kind in Config.slow_kinds (slow lift and carry)
        self.grasp_kind, self.grasp_note = 'generic', ''
        # v3 merge: the last drop() ended because the object was lost before the release (tools' holding() check or
        # fix_multi's lost_in_transit); run() re-picks a lost tool at once, anything else waits for the revisit pass
        self.last_lost = False
        self.cycles: dict = {}  # pick-and-place cycles per goal (obj, kind, dest) (Config.max_goal_cycles)
        self.repicks: dict = {}  # immediate tool re-picks used per goal (Config.tool_repick)
        # fix2_reset: objects whose goal already held at reset (set by the driver, Config.reset_partial); counted as
        # done, never picked
        self.pre_done: set = set()
        # fix2_stack: objects of order-agnostic stacked chains (towers are looked for among these only)
        self.stack_objs: tuple = tuple(dict.fromkeys(o for st in stages for g in st.goals if g.stack for o in g.stack))

    # -- frames
    def r_base(self, eef_rot: np.ndarray) -> np.ndarray:
        return eef_rot @ self.r_off.T

    def tcp_of(self, eef_pos: np.ndarray, eef_rot: np.ndarray) -> np.ndarray:
        return eef_pos + self.cfg.tcp_depth * self.r_base(eef_rot)[:, 2]

    def command(self, tcp: np.ndarray, rbase: np.ndarray, phase: str) -> Command:
        eef = tcp - self.cfg.tcp_depth * rbase[:, 2]
        return Command(eef, rbase @ self.r_off, self.grip, phase)

    def topdown(self, closing_world: np.ndarray) -> np.ndarray:
        """base_link rotation pointing the fingers straight down, closing along ±closing_world; the sign nearer now."""
        z_w = np.array([0.0, 0.0, -1.0])
        a = self.closing_local
        b = np.cross(np.array([0.0, 0.0, 1.0]), a)
        local = np.stack([a, b, np.array([0.0, 0.0, 1.0])], axis=1)
        best, best_ang = None, 1e9
        for sgn in (1.0, -1.0):
            n = sgn * closing_world
            world = np.stack([n, np.cross(z_w, n), z_w], axis=1)
            r = world @ local.T
            ref = getattr(self, 'home_rbase', None)
            ref = ref if ref is not None else self.cmd_rbase
            ang = rot_angle(ref, r) if ref is not None else 0.0  # nearest home: no wrist wind-up over many picks
            if ang < best_ang:
                best, best_ang = r, ang
        return best

    # -- primitives (generators yielding Commands; the driver sends back the next State)
    def _step(self, cmd: Command) -> Iterator[Command]:
        self.state = yield cmd
        if getattr(self.state, 'done_objs', None):
            self.counted_objs |= set(self.state.done_objs)
        if getattr(self.state, 'progress_groups', None):
            self.tracked_objs |= set(self.state.progress_groups)
        if self.state.done:
            raise EpisodeOver

    def move(self, tcp_goal, rbase_goal, speed, phase, settle=True):
        tcp_goal = np.asarray(tcp_goal, dtype=float)
        p0, r0 = self.cmd_tcp.copy(), self.cmd_rbase.copy()
        dist = float(np.linalg.norm(tcp_goal - p0))
        ang = rot_angle(r0, rbase_goal)
        n = max(1, math.ceil(dist / (speed * self.cfg.dt)), math.ceil(ang / (self.cfg.rot_speed * self.cfg.dt)))
        for i in range(1, n + 1):
            s = i / n
            self.cmd_tcp = p0 + (tcp_goal - p0) * s
            self.cmd_rbase = slerp_mat(r0, rbase_goal, s)
            yield from self._step(self.command(self.cmd_tcp, self.cmd_rbase, phase))
        if settle:
            for _ in range(self.cfg.settle_max):
                tcp = self.tcp_of(self.state.eef_pos, self.state.eef_rot)
                if np.linalg.norm(tcp - tcp_goal) < self.cfg.settle_tol:
                    break
                yield from self._step(self.command(self.cmd_tcp, self.cmd_rbase, phase + ':settle'))

    def wait(self, steps, phase):
        for _ in range(steps):
            yield from self._step(self.command(self.cmd_tcp, self.cmd_rbase, phase))

    def wait_grip(self, closed: bool, phase):
        """Hold the pose until the gripper reading has settled (it starts moving ~0.8 s after the command and
        takes ~0.5 s more): closed = moved and steady for 3 steps; open = below 0.05."""
        c = self.cfg
        last, steady = None, 0
        for i in range(c.grip_max_steps):
            yield from self._step(self.command(self.cmd_tcp, self.cmd_rbase, phase))
            g = self.state.grip
            if not closed and g < 0.05 and i >= 2:
                return
            if closed and g > 0.05:
                steady = steady + 1 if last is not None and abs(g - last) < 0.01 else 0
                if steady >= 3:
                    return
            last = g

    # -- geometry
    def transit_z(self, extra_below: float = 0.0, exclude=(), cap: float | None = None) -> float:
        c, s = self.cfg, self.state
        tops = [b.top for name, b in s.boxes.items() if name != self.held and name not in exclude]
        z = max(tops + [s.table_z]) + c.transit_margin + extra_below
        hi = s.table_z + c.transit_max if cap is None else cap
        return float(np.clip(z, s.table_z + c.transit_min, hi))

    def grasp_pose(self, box: Box, attempt: int, name: str = ''):
        """attempt 0: the middle cross-section; 1: the same 1 cm lower; 2: a section 2.5 cm off the middle,
        or across the long axis for a short object. Too wide: a hollow object by its rim wall, anything else by
        its narrowest part that fits (a toy's tail or neck).

        v3 priority (first that applies wins; each step is behind its own Config flag, all off = v2):
          1. tool through the centre of mass   (fix_tools: tool name and Box.com known; no candidate -> go on)
          2. slab: lower fingertip floor only (fix_objects: low flat slab; it changes z_floor, not the section)
          3. stalk by name                     (fix_objects: stem_words, e.g. pumpkins; no stalk -> go on)
          4. tipped hollow object, base end     (v2)
          5. figurine section                   (v2)
          6. generic middle / handle neck / attempt-2 sections / across the long axis (v2; 'neck' kind: fix_objects)
          7. hollow: lidded vessel -> skip (fix_objects), else rim grasp (v2)
          8. narrowest section that fits        (v2)
          9. cap/neck band of a tall object     (fix_shelf: shelf goals only)
         10. last resorts for a too-wide object: stalk of a round object, chord of a low round one (fix_objects)
         11. None (skipped as wider than the gripper / lidded)
        Sets self.grasp_kind ('generic', 'tool', 'slab', 'stem', 'neck', 'chord', 'cap') and self.grasp_note."""
        c, s = self.cfg, self.state
        self.grasp_kind, self.grasp_note = 'generic', ''
        z_floor = s.table_z + (c.tip_length - c.tcp_depth) + c.tip_clear
        if box.height < c.thin_h and box.bottom < s.table_z + 0.01:  # flat on the table: pads over its whole edge
            z_floor = s.table_z + (c.tip_length - c.tcp_depth) + min(c.tip_clear, c.thin_tip_clear)
        # 1. tools (fix_tools)
        if c.tool_grasp and self.is_tool(name) and getattr(box, 'com', None) is not None:
            g = self.tool_grasp(box, name, attempt, z_floor)
            if g is not None:
                self.grasp_kind = 'tool'
                return g  # no candidate (or all tried): the paths below
        hollow = any(w in name.lower() for w in c.hollow_words)
        up = getattr(box, 'up', None)
        mid = box.section(0.0)
        tipped = False
        options = []
        # 2. slab (fix_objects)
        if c.slab_grasp and not hollow and c.thin_h <= box.height < c.slab_h and box.bottom < s.table_z + 0.01 \
                and mid is not None and c.slab_min_w <= mid[2] <= c.max_open:
            # a low slab (frozen vegetable block): fingertips down to the thin-object clearance, pads over its edge
            z_floor = s.table_z + (c.tip_length - c.tcp_depth) + min(c.tip_clear, c.thin_tip_clear)
            self.grasp_kind = 'slab'
        # 3. stalk by name (fix_objects)
        if c.stem_grasp and not hollow and any(w in name.lower() for w in c.stem_words):
            g = self.stem_grasp(box, attempt, z_floor)
            if g is not None:
                return g
        # 4. tipped hollow object (v2)
        if hollow and c.tipped_grasp and up is not None and float(up[2]) < math.cos(math.radians(c.tipped_deg)) \
                and (mid is None or mid[2] > c.max_open):
            # too wide and lying on its side (a tipped mug): its rim faces sideways, so no rim grasp; close across
            # its narrow base end instead, on every attempt. Prefer a few mm of finger clearance.
            sec = box.end_section(up, c.max_open - c.tipped_margin) or box.end_section(up, c.max_open)
            if sec is not None:
                options, tipped = [sec], True
        # 5. figurine (v2)
        if c.toy_grasp and not hollow and any(w in name.lower() for w in c.toy_words) \
                and box.height >= c.thin_h:
            # a figurine (lying lizard): clean section nearest its mass, pads at the section's widest band,
            # the same section on every attempt (0.5 cm lower each time); no fit -> the generic path below
            toy = box.toy_section(c.max_open, c.toy_pad_half, c.toy_margin)
            if toy is not None:
                (xy, direction, width, top, bottom), z_eq = toy
                z = max(min(z_eq, top - 0.01) - 0.005 * attempt, z_floor)
                return np.array([xy[0], xy[1], z]), self.topdown(direction), width
        # 6. generic (v2)
        neck = None
        if not tipped:
            options = [mid]
            if float(np.ptp(box.t)) > c.long_obj and mid is not None and mid[2] > c.handle_w:
                neck = box.narrowest_section(c.handle_w)
                if neck is not None:
                    options = [neck]
            if attempt >= 2:
                options = [box.across_long(), box.section(0.025), box.section(-0.025)] + options
            options = [o for o in options if o is not None and o[2] <= c.max_open]
            if not options:
                sec = box.section(0.0)
                if sec is not None and box.across_long()[2] <= c.max_open:
                    options = [box.across_long()]
        # 7. hollow: lidded skip (fix_objects), rim (v2)
        if not options and hollow:
            if c.lid_skip and box.lidded():
                self.grasp_note = 'lidded vessel: top is a knob, no rim to pinch'
                return None
            heavy = any(w in name.lower() for w in c.heavy_words)
            g = self.rim_grasp(box, attempt, z_floor, c.rim_depth_heavy if heavy else None)
            if g is not None:
                return g
        # 8. narrowest section (v2)
        if not options:
            sec = box.narrowest_section(c.max_open)
            if sec is not None:
                options = [sec]
        # 9. cap/neck band for shelf goals (fix_shelf)
        if not options and c.shelf_mode and self.shelf_goal and not hollow and box.height >= 0.10:
            # a tall object too wide everywhere along its long axis (utilityjug_a01: 9.6 cm body, 3.3 cm cap): its
            # cap/neck from above; only for shelf goals, where it was skipped as 'wider than the gripper'
            band = box.points[box.points[:, 2] > box.top - c.top_band]
            if len(band) >= 8:
                bb = Box(band)
                w = float(np.ptp(bb.s))
                if 0.012 <= w <= c.max_open - 0.01:
                    z = max(box.top - c.top_depth, z_floor)
                    self.grasp_kind = 'cap'
                    return np.array([bb.center[0], bb.center[1], z]), self.topdown(bb.short.copy()), w
        # 10. last resorts for an object wider than the gripper (fix_objects; before: no grasp, the goal was skipped)
        if not options and not hollow:
            axes = [e for _, e in box.horizontal_axes()]
            if c.stem_grasp and axes[0] > 0 and axes[1] / axes[0] < c.stem_round:
                g = self.stem_grasp(box, attempt, z_floor)
                if g is not None:
                    return g
            if c.chord_grasp and box.height <= c.chord_max_h:
                cands = box.chord_sections(c.max_open - c.chord_margin)
                if cands:
                    # the side nearer the robot first; the other side on the retry; attempt 2: 4 mm further out
                    cands.sort(key=lambda oc: float(np.linalg.norm(oc[1][0])))
                    o, sec = cands[min(attempt, len(cands) - 1)] if attempt < 2 else cands[0]
                    if attempt >= 2:
                        far = box.section(o + math.copysign(0.004, o))
                        sec = far if far is not None and 0.02 <= far[2] <= c.max_open - c.chord_margin else sec
                    options = [sec]
                    self.grasp_kind = 'chord'
        if not options:
            return None
        if neck is not None and options[0] is neck and float(np.ptp(box.t)) > c.neck_slow_len:
            self.grasp_kind = 'neck'
        xy, direction, width, top, bottom = options[0]
        z = min((top + bottom) / 2.0, top - 0.02)
        z = max(z, top - c.finger_reach, z_floor)
        if not tipped:  # a lying cylinder is held at its equator: lower pads would squeeze it up and out
            z = max(z - 0.01 * attempt, z_floor)
        tcp = np.array([xy[0], xy[1], z])
        return tcp, self.topdown(direction), width

    def is_tool(self, name: str | None) -> bool:
        return bool(name) and self.cfg.tool_grasp and any(w in name.lower() for w in self.cfg.tool_words)

    def tool_candidates(self, box: Box, name: str, z_floor: float) -> list:
        """Top-down grasps of a tool through its centre of mass, best first: (cost, closing dir xy, centre xy, width,
        z). For each closing direction d (and pad-width direction e) a strip of pad width along d is cut through the
        COM (or up to tool_max_off beside it); a run of the strip's points that fits the gripper is a candidate if
          - the open fingers' columns hold no point of the tool or of any neighbour (nothing to land on, nothing
            else squeezed), and the palm clears everything above the finger reach;
          - its contact edges agree on both halves of the pad (parallel faces, so the squeeze does not wedge it out).
        Cost: the COM offset across the closing direction (it twists the tool about the closing axis, which only pad
        torsion friction resists) plus tool_du_w times the offset along it."""
        c, s = self.cfg, self.state
        com = np.asarray(box.com, dtype=float)
        P = box.points
        xy, z = P[:, :2], P[:, 2]
        oth = [b.points for n, b in s.boxes.items() if n != name and n not in TABLE_NAMES and n != self.held]
        O = np.concatenate(oth) if oth else np.zeros((0, 3))
        if len(O):
            O = O[np.linalg.norm(O[:, :2] - com[:2], axis=1) < 0.4]
        half_open, ft, fh = c.tool_open / 2.0, c.tool_finger_t, c.tool_finger_half
        n_off = int(round(c.tool_max_off / 0.005))
        offs = [0.0] + [sg * 0.005 * k for k in range(1, n_off + 1) for sg in (1.0, -1.0)]
        out = []
        for k in range(c.tool_dirs):
            th = math.pi * k / c.tool_dirs
            d = np.array([math.cos(th), math.sin(th)])
            e = np.array([-d[1], d[0]])
            u, v = xy @ d, xy @ e
            cu, cv = float(com[:2] @ d), float(com[:2] @ e)
            ou, ov = (O[:, :2] @ d, O[:, :2] @ e) if len(O) else (np.zeros(0), np.zeros(0))
            for dv in offs:
                v0 = cv + dv
                strip = np.abs(v - v0) < c.tool_pad_half
                if strip.sum() < 6:
                    continue
                us = np.sort(u[strip])
                segs = np.split(us, np.where(np.diff(us) > 0.008)[0] + 1)
                col = np.abs(v - v0) < fh  # the finger columns (finger width plus TCP error)
                ocol = np.abs(ov - v0) < fh
                for i in range(len(segs)):
                    for j in range(i, len(segs)):
                        lo, hi = float(segs[i][0]), float(segs[j][-1])
                        w = hi - lo
                        if w > c.max_open - c.tool_margin:
                            break
                        if w < 0.01:
                            continue
                        uc = (lo + hi) / 2.0
                        sel = strip & (u >= lo - 1e-9) & (u <= hi + 1e-9)
                        top, bot = float(z[sel].max()), float(z[sel].min())
                        zg = min((top + bot) / 2.0, top - 0.02)
                        zg = max(zg, top - c.finger_reach, z_floor)
                        # palm: whatever stands above the finger reach under it raises the grasp (or rules it out)
                        palm = (np.abs(u - uc) < c.tool_palm[0]) & (np.abs(v - v0) < c.tool_palm[1])
                        hz = [float(z[palm].max())] if palm.any() else []
                        if len(O):
                            opalm = (np.abs(ou - uc) < c.tool_palm[0]) & (np.abs(ov - v0) < c.tool_palm[1])
                            if opalm.any():
                                hz.append(float(O[opalm, 2].max()))
                        if hz and max(hz) - c.finger_reach + 0.005 > zg:
                            zg = max(hz) - c.finger_reach + 0.005
                            if zg > top - 0.012:
                                continue
                        tip = zg - (c.tip_length - c.tcp_depth)
                        # own points between or under the open fingers outside the run, at or above the fingertips
                        land = col & (z > tip) & (((u >= uc - half_open - ft) & (u < lo - 0.002))
                                                  | ((u > hi + 0.002) & (u <= uc + half_open + ft)))
                        if land.any():
                            continue
                        if len(O) and (ocol & (np.abs(ou - uc) <= half_open + ft) & (O[:, 2] > tip)).any():
                            continue  # a neighbour (bin wall, another tool) under a finger or between the pads
                        band = sel & (z > tip) & (z < zg + 0.02)  # what the pads touch
                        b1, b2 = band & (v < v0), band & (v >= v0)
                        if b1.sum() < 3 or b2.sum() < 3:
                            continue
                        if abs(float(u[b1].min() - u[b2].min())) > c.tool_par_tol \
                                or abs(float(u[b1].max() - u[b2].max())) > c.tool_par_tol:
                            continue
                        cost = abs(dv) + c.tool_du_w * abs(uc - cu)
                        out.append((cost, d, d * uc + e * v0, w, zg))
        out.sort(key=lambda r: r[0])
        return out

    def tool_grasp(self, box: Box, name: str, attempt: int, z_floor: float):
        """The attempt-th distinct tool_candidates() grasp (a new spot or a turned hand each try); None when there
        are fewer (the caller falls back to the generic section grasp)."""
        cands = self.tool_candidates(box, name, z_floor)
        com_xy = np.asarray(box.com, dtype=float)[:2]
        near = [cd for cd in cands if float(np.linalg.norm(cd[2] - com_xy)) <= self.cfg.tool_com_max] \
            if self.cfg.tool_com_max > 0 else []
        cycle = bool(near)
        if near:
            cands = near
        picked = []
        for cand in cands:
            if any(np.linalg.norm(cand[2] - p[2]) < 0.012 and abs(float(cand[1] @ p[1])) > math.cos(math.radians(20))
                   for p in picked):
                continue
            picked.append(cand)
            if len(picked) > attempt:
                break
        if len(picked) <= attempt and not cycle:
            if attempt == 0:
                self.log.append(f'{name}: no tool grasp through the COM, generic grasp')
            return None
        cost, d, cxy, w, zg = picked[attempt % len(picked)]
        com = np.asarray(box.com, dtype=float)
        self.log.append(f'{name}: tool grasp {attempt} at {np.round(cxy, 3).tolist()} z {zg:.3f} width {w:.3f} '
                        f'closing {math.degrees(math.atan2(d[1], d[0])):.0f} deg, '
                        f'{float(np.linalg.norm(cxy - com[:2])):.3f} m from COM')
        return np.array([cxy[0], cxy[1], zg]), self.topdown(np.array([d[0], d[1], 0.0])), w

    def holding(self, obj: str) -> bool:
        """The fingers did not close on air and the object is still off the table (tools only use this)."""
        s, c = self.state, self.cfg
        b = s.boxes.get(obj)
        return s.grip < c.tool_grip_empty and b is not None and b.bottom > s.table_z + 0.01

    def rim_grasp(self, box: Box, attempt: int, z_floor: float, depth: float | None = None):
        """Grasp a mug / bowl wall at the rim: on the side with the smallest radius (not the handle), preferring the
        side facing the robot; fingers close radially across the wall."""
        c = self.cfg
        rim = box.rim()
        if rim is None:
            return None
        centre, dirs = rim
        r_min = min(r for _, r in dirs)
        to_robot = -np.append(centre, 0.0)
        to_robot /= (np.linalg.norm(to_robot) or 1.0)
        # sides within 1 cm of the smallest radius (no handle), the one most toward the robot; retries turn 45 deg
        ok = [(d, r) for d, r in dirs if r < r_min + 0.01]
        ok.sort(key=lambda dr: -float(np.dot(dr[0], to_robot)))
        d, r = ok[min(attempt, len(ok) - 1)] if attempt < 2 else ok[(len(ok) // 3) % len(ok)]
        xy = centre + d[:2] * max(r - c.rim_wall, 0.0)
        z = max(box.top - (c.rim_depth if depth is None else depth) - 0.005 * attempt, z_floor, box.bottom + (c.tip_length - c.tcp_depth) + 0.008)
        z = min(z, box.top - 0.005)
        return np.array([xy[0], xy[1], z]), self.topdown(d), 0.0

    def stem_grasp(self, box: Box, attempt: int, z_floor: float):
        """Pinch the stalk on top (see Config.stem_grasp): fingertips just above its base, so the open fingers clear
        the wider shoulder below; retry 3 mm lower, then turned 90 degrees. None without a stalk."""
        c = self.cfg
        st = box.stem(c.stem_max_w, c.stem_min_h)
        if st is None or st[2] > c.max_open:
            return None
        xy, n, width, base, _ = st
        if attempt >= 2:
            n = np.array([-n[1], n[0], 0.0])
        tip = base + c.stem_tip_clear - 0.003 * min(attempt, 1)
        z = max(tip + (c.tip_length - c.tcp_depth), z_floor)
        self.grasp_kind = 'stem'
        return np.array([xy[0], xy[1], z]), self.topdown(n), width

    def go_transit(self, xy, rbase, extra_below, phase, z_min: float | None = None, cap: float | None = None, exclude=()):
        """``z_min``/``cap``/``exclude`` are only passed by the shelf placements (fix_shelf; other callers: unchanged)."""
        tz = self.transit_z(extra_below, exclude, cap)
        if z_min is not None:
            tz = max(tz, min(z_min, cap if cap is not None else z_min))
        if self.cmd_tcp[2] < tz - 0.02:
            yield from self.move([self.cmd_tcp[0], self.cmd_tcp[1], tz], self.cmd_rbase, self.cfg.speed_slow, phase + ':up', settle=False)
        yield from self.move([xy[0], xy[1], tz], rbase, self.carry_speed(), phase + ':over')

    def carry_speed(self) -> float:
        """Fast, unless something about the held object asks for slower; then the slowest that applies (v3):
        rim-pinched (v2) / slow grasp kind (fix_objects) / shelf goal (fix_shelf): speed_rim_carry (0.10);
        a tool (fix_tools): tool_carry_speed (0.15)."""
        c = self.cfg
        if self.held is None:
            return c.speed_fast
        speeds = [c.speed_fast]
        if getattr(self, 'held_rim', False) or getattr(self, 'held_slow', False) or self.shelf_goal:
            speeds.append(c.speed_rim_carry)
        if self.is_tool(self.held):
            speeds.append(c.tool_carry_speed)
        return min(speeds)

    def _grasped(self, obj: str, rim_held: bool, slow: bool):
        """Bookkeeping of a successful pick (all branches)."""
        self.held = obj
        self.held_rim = rim_held
        self.held_slow = slow
        self.picks_ok += 1
        self.held_dz = float(self.state.boxes[obj].center[2] - self.tcp_of(self.state.eef_pos, self.state.eef_rot)[2])

    def _released(self):
        """Bookkeeping of an open hand (all branches)."""
        self.held, self.held_rim, self.held_slow, self.held_dz = None, False, False, None

    # -- skills
    def pick(self, obj: str):
        """v3 order per try: unreachable skip (fix_multi) -> grasp_pose (its own priority list) -> shelf-clear
        section (fix_shelf, generic/neck grasps only) -> approach / blocked check / close (slab: extra wait) ->
        lift (under a shelf: small lift + slide out, fix_shelf) -> tool slip check (fix_tools) -> rise check."""
        c = self.cfg
        attempt, tries = 0, 0
        while tries <= c.retries:
            tries += 1
            box = self.state.boxes.get(obj)
            if box is None:
                self.log.append(f'{obj}: no box')
                return False
            r_xy = float(np.hypot(box.center[0], box.center[1]))
            if c.skip_unreachable and (box.center[2] < self.state.table_z or r_xy > c.reach_max):
                # fell off the table / thrown out of reach (reset collisions): every grasp would miss, and reaching
                # at full stretch sweeps the arm over the other objects
                self.log.append(f'{obj}: unreachable (centre {np.round(box.center, 3).tolist()}, r {r_xy:.2f} m), skipped')
                self.hopeless.add(obj)
                return False
            g = self.grasp_pose(box, attempt, obj)
            if g is None:
                note = getattr(self, 'grasp_note', '')
                self.log.append(f'{obj}: {note or "wider than the gripper"} (section {(box.section(0.0) or (0, 0, 0))[2]:.3f} m, axes {[round(a[1], 3) for a in box.horizontal_axes()]}), skipped')
                self.hopeless.add(obj)
                return False
            tcp, rbase, width = g
            rim_held = width == 0.0  # rim_grasp returns width 0
            kind = getattr(self, 'grasp_kind', 'generic')
            if c.shelf_mode and not rim_held and kind in ('generic', 'neck') and self.shelf_names(exclude=(obj,)):
                # tool grasps check their own clearance against every neighbour; stalk/chord/slab/cap grasps are
                # tied to one spot of the object: neither is moved
                g2 = self.shelf_clear_grasp(box, obj, tcp, rbase, attempt)
                if g2 is not None:
                    tcp, rbase, width = g2
            if c.finger_clear and not rim_held and kind in ('generic', 'neck') and box.height >= c.finger_clear_min_h:
                g3 = self.finger_clear_grasp(box, obj, tcp, rbase)
                if g3 is not None:
                    tcp, rbase, width = g3
            slow = kind in c.slow_kinds
            self.grip = 0.0
            yield from self.go_transit(tcp[:2], rbase, 0.0, f'pick {obj}')
            yield from self.move(tcp + [0, 0, c.approach_h], rbase, c.speed_fast, f'pick {obj}:approach')
            yield from self.move(tcp, rbase, c.speed_slow, f'pick {obj}:descend')
            z0 = self.state.boxes[obj].center[2]
            meas = self.tcp_of(self.state.eef_pos, self.state.eef_rot)
            self.log.append(f'{obj}: grasp {attempt} tcp {np.round(meas, 3).tolist()} target {np.round(tcp, 3).tolist()} '
                            f'down {np.round(self.r_base(self.state.eef_rot)[:, 2], 2).tolist()}'
                            f'{"" if kind == "generic" else f" [{kind}]"}')
            if float(np.linalg.norm(meas - tcp)) > c.blocked_dist and tries <= c.retries:
                self.picks_failed += 1
                self.log.append(f'{obj}: grasp {attempt} blocked ({float(np.linalg.norm(meas - tcp)):.3f} m short), '
                                f'backing up, next pose attempt {max(attempt + 1, 2)}')
                yield from self.move(tcp + [0, 0, c.approach_h], rbase, c.speed_slow, f'pick {obj}:back', settle=False)
                attempt = max(attempt + 1, 2)
                continue
            self.grip = 1.0
            yield from self.wait_grip(True, f'pick {obj}:close')
            if kind == 'slab' and c.slab_close_wait:
                yield from self.wait(c.slab_close_wait, f'pick {obj}:close')
            lift_speed = c.speed_rim_lift if (rim_held or slow) else c.speed_slow
            under = self.under_shelf(obj, tcp) if (c.shelf_mode and not rim_held) else None
            if under is not None:
                # the object lies under an upper shelf (spatula on the wire shelf's middle deck): lift only a few cm,
                # slide it out along its long axis past the shelf's edge, then lift the rest
                small, pull = under
                yield from self.move(tcp + [0, 0, small], rbase, min(lift_speed, c.speed_slow), f'pick {obj}:lift', settle=False)
                rose = self.state.boxes[obj].center[2] - z0
                up_ok = rose > min(c.grasp_rise, 0.5 * small)
                if up_ok:
                    out = tcp + [pull[0], pull[1], small]
                    self.log.append(f'{obj}: under a shelf, lift {small:.3f} m, slide {float(np.hypot(*pull)):.3f} m out')
                    yield from self.move(out, rbase, min(lift_speed, c.speed_slow), f'pick {obj}:slide', settle=False)
                    yield from self.move(out + [0, 0, c.lift_h - small], rbase, lift_speed, f'pick {obj}:lift2', settle=False)
                    rose = self.state.boxes[obj].center[2] - z0
            else:
                tz0 = self.tcp_of(self.state.eef_pos, self.state.eef_rot)[2]
                yield from self.move(tcp + [0, 0, c.lift_h], rbase, lift_speed, f'pick {obj}:lift', settle=False)
                rose = self.state.boxes[obj].center[2] - z0
                up_ok = rose > c.grasp_rise
                if c.slip_slow and up_ok and not slow:
                    slip = float(self.tcp_of(self.state.eef_pos, self.state.eef_rot)[2] - tz0 - rose)
                    if slip > c.slip_slow_dz:  # it slides in the pads: a fast carry shakes it out
                        slow = True
                        self.log.append(f'{obj}: slid {slip:.3f} m in the grip during the lift, slow carry')
            if up_ok and self.is_tool(obj):
                # a tool held off its COM keeps turning about the pads after the rise and drops a second later
                # (ToolOrganization 11 Dec: both hammers "picked", both lost on the way up): hold, then look again
                yield from self.wait(c.tool_slip_steps, f'pick {obj}:check')
                rose = self.state.boxes[obj].center[2] - z0
                if not self.holding(obj) or rose <= c.grasp_rise:
                    up_ok = False
                    rose = min(rose, 0.0)
                    self.log.append(f'{obj}: grasp {attempt} slipped after the lift (grip {self.state.grip:.2f})')
            if up_ok:
                self._grasped(obj, rim_held, slow)
                return True
            self.picks_failed += 1
            self.log.append(f'{obj}: grasp {attempt} failed (rose {rose:.3f} m)')
            self.grip = 0.0
            yield from self.wait_grip(False, f'pick {obj}:reopen')
            attempt += 1
        return False

    def finger_hits(self, obj: str, tcp, rbase) -> int:
        """fix2_tools: neighbour points in the open fingers' columns (or between the open pads) above the fingertips
        of a top-down grasp at ``tcp``: what the descent would land on."""
        c, s = self.cfg, self.state
        cl = rbase @ self.closing_local
        cl = np.array([cl[0], cl[1]]) / (float(np.hypot(cl[0], cl[1])) or 1.0)
        side = np.array([-cl[1], cl[0]])
        tip = float(tcp[2]) - (c.tip_length - c.tcp_depth)
        n = 0
        for name, b in s.boxes.items():
            if name == obj or name in TABLE_NAMES or name == self.held:
                continue
            p = b.points
            d = p[:, :2] - np.asarray(tcp[:2])
            n += int(np.sum((p[:, 2] > tip) & (np.abs(d @ side) < c.tool_finger_half)
                            & (np.abs(d @ cl) <= c.tool_open / 2.0 + c.tool_finger_t)))
        return n

    def finger_clear_grasp(self, box: Box, obj: str, tcp, rbase):
        """fix2_tools (Config.finger_clear): None when the planned grasp's finger columns are clear of neighbours (or no
        clear alternative exists); else the best tool_candidates() grasp anchored on the planned point (its closing
        direction turned, the point moved at most finger_clear_shift)."""
        c, s = self.cfg, self.state
        hits = self.finger_hits(obj, tcp, rbase)
        if hits < c.finger_clear_pts:
            return None
        z_floor = s.table_z + (c.tip_length - c.tcp_depth) + c.tip_clear
        had, old = hasattr(box, 'com'), getattr(box, 'com', None)
        try:
            box.com = np.asarray(tcp, dtype=float).copy()
            cands = self.tool_candidates(box, obj, z_floor)
        finally:
            if had:
                box.com = old
            else:
                del box.com
        for cost, d, cxy, w, zg in cands:
            if float(np.linalg.norm(np.asarray(cxy) - np.asarray(tcp[:2]))) > c.finger_clear_shift:
                continue
            cand = np.array([cxy[0], cxy[1], zg])
            rb = self.topdown(np.array([d[0], d[1], 0.0]))
            if self.finger_hits(obj, cand, rb) >= c.finger_clear_pts:
                continue
            self.log.append(f'{obj}: {hits} neighbour points under the open fingers, grasp turned to closing '
                            f'{math.degrees(math.atan2(d[1], d[0])):.0f} deg at {np.round(cand, 3).tolist()}')
            return cand, rb, w
        self.log.append(f'{obj}: {hits} neighbour points under the open fingers, no clear turn')
        return None

    def insert_floor(self, obj: str, dbox: Box):
        """fix2_tools (Config.deep_insert): the z the held object's bottom may be lowered to inside a deep, narrow
        container (utensil holder) when the object hangs deeper than the container; None otherwise."""
        c = self.cfg
        if not c.deep_insert or self.held != obj:
            return None
        depth = float(dbox.top - dbox.bottom)
        wide = max(l for _, l in dbox.horizontal_axes())
        if depth < c.insert_min_depth or wide > c.insert_max_w or self.held_below() < depth:
            return None
        return float(dbox.bottom + c.insert_gap)

    # -- shelves
    def is_shelf(self, name) -> bool:
        return bool(name) and any(w in str(name).lower() for w in self.cfg.shelf_words)

    def shelf_names(self, exclude=()) -> list[str]:
        return [n for n in self.state.boxes if n not in exclude and self.is_shelf(n)]

    def overhead_hits(self, tcp, rbase, exclude=(), half_close: float = 0.075, half_side: float = 0.045) -> int:
        """Shelf points above the hand's footprint (open fingers along the closing direction, palm across it) and
        higher than 2 cm over the TCP: the top-down descent would land on them."""
        cl = rbase @ self.closing_local
        cl = np.array([cl[0], cl[1]]) / (float(np.hypot(cl[0], cl[1])) or 1.0)
        side = np.array([-cl[1], cl[0]])
        n = 0
        for name in self.shelf_names(exclude):
            p = self.state.boxes[name].points
            d = p[:, :2] - np.asarray(tcp[:2])
            n += int(np.sum((p[:, 2] > tcp[2] + 0.02) & (np.abs(d @ cl) < half_close) & (np.abs(d @ side) < half_side)))
        return n

    def shelf_clear_grasp(self, box: Box, obj: str, tcp, rbase, attempt: int):
        """None when the planned grasp has nothing of a shelf above the hand; else the cross-section along the
        object's long axis, nearest the planned one, whose descent is clear (spatula_01: the handle part sticking out
        of the wire shelf). Still blocked everywhere: None (the old pose)."""
        c, s = self.cfg, self.state
        if self.overhead_hits(tcp, rbase, (obj,)) == 0:
            return None
        z_floor = s.table_z + (c.tip_length - c.tcp_depth) + c.tip_clear
        t_med = float(np.median(box.t))
        off0 = float((np.asarray(tcp[:2]) - box.xy_mean) @ box.long[:2]) - t_med
        best = None
        for off in np.arange(float(box.t.min()) - t_med + 0.015, float(box.t.max()) - t_med - 0.015 + 1e-9, 0.01):
            sec = box.section(float(off))
            if sec is None or not (0.004 <= sec[2] <= c.max_open - 0.005):
                continue
            xy, direction, width, top, bottom = sec
            z = min((top + bottom) / 2.0, top - 0.02)
            z = max(z - 0.005 * min(attempt, 2), top - c.finger_reach, z_floor)
            cand = np.array([xy[0], xy[1], z])
            rb = self.topdown(direction)
            if self.overhead_hits(cand, rb, (obj,)) > 0:
                continue
            if best is None or abs(off - off0) < best[0]:
                best = (abs(off - off0), cand, rb, width)
        if best is None:
            self.log.append(f'{obj}: grasp under a shelf, no clear section')
            return None
        self.log.append(f'{obj}: grasp moved {best[0]:.3f} m along the object, clear of the shelf above')
        return best[1], best[2], best[3]

    def under_shelf(self, obj: str, tcp):
        """(small lift, horizontal pull vector) when part of ``obj`` lies under a shelf's upper deck, else None."""
        c, s = self.cfg, self.state
        b = s.boxes.get(obj)
        if b is None:
            return None
        u = b.long[:2] / (float(np.linalg.norm(b.long[:2])) or 1.0)
        side = np.array([-u[1], u[0]])
        sign = 1.0 if float((np.asarray(tcp[:2]) - b.xy_mean) @ u) >= 0 else -1.0  # pull toward the grasped end
        u = sign * u
        ot = (b.points[:, :2] - b.xy_mean) @ u
        os_ = (b.points[:, :2] - b.xy_mean) @ side
        lo_s, hi_s = float(os_.min()) - 0.01, float(os_.max()) + 0.01
        gap, front = None, None
        for name in self.shelf_names((obj,)):
            p = s.boxes[name].points
            d = p[:, :2] - b.xy_mean
            pt, ps = d @ u, d @ side
            m = (p[:, 2] > b.top + 0.005) & (ps >= lo_s) & (ps <= hi_s) & (pt >= float(ot.min())) & (pt <= float(ot.max()))
            if not m.any():
                continue
            g = float(p[m, 2].min()) - b.top
            f = float(pt[m].max())
            gap = g if gap is None else min(gap, g)
            front = f if front is None else max(front, f)
        if gap is None:
            return None
        small = float(np.clip(gap - 0.03, 0.02, 0.05))
        dist = float(np.clip(front - float(ot.min()) + 0.03, 0.0, c.shelf_pull_max))
        return small, u * dist

    def shelf_levels(self, b: Box, bin_: float = 0.01, win: float = 0.015, n_long: int = 10):
        """Decks/beams of a shelf: z-bands whose points cover most of its long axis (posts and uprights do not),
        merged into [(underside z, surface z)] ascending."""
        c = self.cfg
        t = b.t
        span = float(np.ptp(t)) or 1.0
        idx = np.clip(((t - float(t.min())) / span * n_long).astype(int), 0, n_long - 1)
        zs = np.arange(b.bottom, b.top + 1e-9, bin_)
        flags = []
        for z0 in zs:
            m = np.abs(b.points[:, 2] - z0) <= win
            flags.append(m.sum() > 0 and len(np.unique(idx[m])) >= c.shelf_level_cover * n_long)
        levels, i = [], 0
        while i < len(zs):
            if not flags[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(zs) and flags[j + 1]:
                j += 1
            m = (b.points[:, 2] >= zs[i] - 0.005) & (b.points[:, 2] <= zs[j] + 0.005)
            z = b.points[m, 2]
            levels.append((float(z.min()), float(z.max())) if len(z) else (float(zs[i]), float(zs[j])))
            i = j + 1
        return levels

    def place_shelf_covered(self, obj: str, dest: str):
        """Onto a shelf whose top is out of reach: the highest reachable covered level with room for the object and
        the hand, entered horizontally through the side facing the robot (large_storage_rack's middle deck at 0.11 m
        under the top deck at 0.73 m). Returns None when there is none (the caller falls back to the old path)."""
        c, s = self.cfg, self.state
        dbox = s.boxes[dest]
        below = self.held_below()
        ob = s.boxes.get(obj)
        h_obj = ob.height if ob is not None else 0.10
        cap = s.table_z + c.shelf_transit_hi
        levels = self.shelf_levels(dbox)
        self.log.append(f'{dest}: levels {[(round(a, 3), round(b_, 3)) for a, b_ in levels]} top {dbox.top:.3f}, '
                        f'{obj} below hand {below:.3f}')
        choice = None
        for i, (lo, hi) in enumerate(levels[:-1]):
            if hi < s.table_z - 0.03 or hi > s.table_z + c.shelf_reach_z:
                continue
            upper = levels[i + 1][0]
            if upper - hi >= h_obj + c.shelf_hand_clear:
                choice = (hi, upper)  # the highest that fits
        if choice is None:
            self.log.append(f'{dest}: no reachable shelf level with room for {obj}')
            return None
        surface, upper = choice
        # a spot on the level, its footprint inside the level, nearest the robot and clear of what already stands there
        r_obj = self.radius(obj)
        m = r_obj + c.shelf_edge_margin
        t_lo, t_hi = float(dbox.t.min()) + m, float(dbox.t.max()) - m
        s_lo, s_hi = float(dbox.s.min()) + m, float(dbox.s.max()) - m
        if t_lo > t_hi or s_lo > s_hi:
            self.log.append(f'{dest}: level too small for {obj}')
            return None
        others = [b for n, b in s.boxes.items() if n not in (obj, dest) and n not in TABLE_NAMES]
        best, best_cost = None, 1e9
        for a in np.linspace(t_lo, t_hi, 41):
            for bb in np.linspace(s_lo, s_hi, 11):
                p = dbox.xy_mean + dbox.long[:2] * a + dbox.short[:2] * bb
                r = float(np.hypot(*p))
                if p[0] < c.ws_x[0] or not c.ws_r[0] <= r <= c.rel_r[1]:
                    continue
                if any(float(np.linalg.norm(p - o.center[:2])) < r_obj + 0.5 * float(np.hypot(*[e for _, e in o.horizontal_axes()])) + 0.01
                       for o in others):
                    continue
                if r < best_cost:
                    best, best_cost = (p, a, bb), r
        if best is None:
            self.log.append(f'{dest}: no free reachable spot on level {surface:.3f}')
            return None
        p, a, bb = best
        # out through the footprint edge that faces the robot base
        to_base = -p / (float(np.linalg.norm(p)) or 1.0)
        edges = [(dbox.long[:2], float(dbox.t.max()) - a), (-dbox.long[:2], a - float(dbox.t.min())),
                 (dbox.short[:2], float(dbox.s.max()) - bb), (-dbox.short[:2], bb - float(dbox.s.min()))]
        n_out, d_edge = max(edges, key=lambda e: float(e[0] @ to_base))
        stage = p + n_out * (d_edge + r_obj + c.shelf_stage_gap)
        tcp_now = self.tcp_of(s.eef_pos, s.eef_rot)
        off = (ob.centroid[:2] - tcp_now[:2]) if ob is not None else np.zeros(2)
        p_tcp, st_tcp = p - off, stage - off
        z_rel = surface + c.release_h + below
        z_carry = z_rel + 0.015
        if z_carry + c.shelf_hand_clear > upper:
            self.log.append(f'{dest}: tight under the upper level ({upper - z_carry:.3f} m above the TCP)')
        self.log.append(f'{obj}: shelf level {surface:.3f} (upper {upper:.3f}) spot [{p[0]:.3f}, {p[1]:.3f}] '
                        f'stage [{stage[0]:.3f}, {stage[1]:.3f}]')
        rbase = self.cmd_rbase
        tag = f'shelf {obj}'
        yield from self.go_transit(st_tcp, rbase, below, tag, cap=cap, exclude=(dest,))
        yield from self.move([st_tcp[0], st_tcp[1], z_carry], rbase, c.speed_slow, tag + ':lower')
        yield from self.move([p_tcp[0], p_tcp[1], z_carry], rbase, c.speed_slow, tag + ':in')
        yield from self.move([p_tcp[0], p_tcp[1], z_rel], rbase, c.speed_slow, tag + ':descend')
        self.grip = 0.0
        yield from self.wait_grip(False, tag + ':open')
        top_rel = (ob.top - tcp_now[2]) if ob is not None else 0.03  # object top above the TCP while held
        up = float(np.clip(top_rel + 0.04, 0.0, max(0.0, upper - c.shelf_hand_clear - z_rel)))
        self._released()
        if up > 0.005:  # fingertips above the object before backing out
            yield from self.move(self.cmd_tcp + [0, 0, up], rbase, c.speed_slow, tag + ':clear', settle=False)
        yield from self.move([st_tcp[0], st_tcp[1], self.cmd_tcp[2]], rbase, c.speed_slow, tag + ':out', settle=False)
        yield from self.move(self.cmd_tcp + [0, 0, c.approach_h], rbase, c.speed_slow, tag + ':retreat', settle=False)
        return True

    def held_below(self) -> float:
        s = self.state
        tcp_now = self.tcp_of(s.eef_pos, s.eef_rot)
        return max(0.0, tcp_now[2] - s.boxes[self.held].bottom) if self.held in s.boxes else 0.05

    def drop(self, obj: str, xy, surface_top: float, tag: str, aim_centroid: bool = False, yaw: float = 0.0,
             z_min: float | None = None, cap: float | None = None, exclude=(), insert: float | None = None):
        """Carry the held object over ``xy``, lower it until its bottom is release_h above ``surface_top``, let go.
        ``aim_centroid``: put the object's hull centroid (what RoboLab's in-container check tests) over ``xy``.
        ``yaw``: turn the hand (and the object with it) this much about the vertical on the way.
        ``z_min``/``cap``/``exclude``: transit height overrides for shelves (fix_shelf).
        Returns True after the release, False when the object was found lost on the way (then self.last_lost):
        tools by grip/height before the transit and before the release (fix_tools), anything by its sink below the
        hand after the transit (fix_multi's lost_in_transit)."""
        c = self.cfg
        self.last_lost = False
        if self.is_tool(obj) and not self.holding(obj):  # lost since the pick check: pick it up again
            return (yield from self._lost(obj, tag))
        below = self.held_below()
        rbase = self.cmd_rbase
        rz = np.eye(3)
        if yaw:
            cy, sy = math.cos(yaw), math.sin(yaw)
            rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
            rbase = rz @ rbase
        s = self.state
        if obj in s.boxes:  # aim the object's centre at xy, not the TCP
            tcp_now = self.tcp_of(s.eef_pos, s.eef_rot)
            ref = s.boxes[obj].centroid if aim_centroid else s.boxes[obj].center
            xy = np.asarray(xy, dtype=float) - rz[:2, :2] @ (ref[:2] - tcp_now[:2])  # the offset turns with the hand
        yield from self.go_transit(xy, rbase, below, f'{tag} {obj}', z_min=z_min, cap=cap, exclude=exclude)
        if self.lost_in_transit(obj):
            self.grip = 0.0
            yield from self.wait_grip(False, f'{tag} {obj}:lost')
            self._released()
            self.last_lost = True
            return False
        z_rel = surface_top + c.release_h + below
        if insert is not None:  # fix2_tools deep_insert: bottom near the container floor, fingertips above the rim
            z_ins = max(insert + below, surface_top + c.insert_hand_clear + (c.tip_length - c.tcp_depth))
            if z_ins < z_rel - 0.01:
                self.log.append(f'{obj}: inserted {z_rel - z_ins:.3f} m deeper than the release over {surface_top:.3f}')
                z_rel = z_ins
        yield from self.move([xy[0], xy[1], z_rel + 0.06], rbase, self.carry_speed(), f'{tag} {obj}:approach', settle=False)
        yield from self.move([xy[0], xy[1], z_rel], rbase, c.speed_slow, f'{tag} {obj}:descend')
        if self.is_tool(obj) and not self.holding(obj):  # lost on the way: let run() pick it up again
            return (yield from self._lost(obj, tag))
        self.grip = 0.0
        yield from self.wait_grip(False, f'{tag} {obj}:open')
        self._released()
        yield from self.move(self.cmd_tcp + [0, 0, c.approach_h], rbase, c.speed_slow, f'{tag} {obj}:retreat', settle=False)
        return True

    def _lost(self, obj: str, tag: str):
        """fix_tools: the tool is no longer in the hand: open, report False (run() re-picks it)."""
        self.log.append(f'{obj}: lost before the release (grip {self.state.grip:.2f})')
        self.grip = 0.0
        yield from self.wait_grip(False, f'{tag} {obj}:open')
        self._released()
        self.last_lost = True
        return False

    def lost_in_transit(self, obj: str) -> bool:
        """fix_multi: the held object slipped out on the way (its centre sank well below where it hung after the lift)."""
        c, s = self.cfg, self.state
        if not c.lost_check or self.held_dz is None or obj not in s.boxes:
            return False
        dz = float(s.boxes[obj].center[2] - self.tcp_of(s.eef_pos, s.eef_rot)[2]) - self.held_dz
        contact = getattr(s, 'contact', None)
        lost = dz < -c.lost_dz_blind or (contact is not None and obj not in contact and dz < -c.lost_dz)
        if lost:
            self.log.append(f'{obj}: lost in transit (sank {-dz:.3f} m below the grasp'
                            f'{", no gripper contact" if contact is not None else ""}), will retry')
        return lost

    def open_side_spot(self, obj: str, dest: str):
        """For object_in_container on a container lying on its side: (centroid xy on the table just past the
        container's open (+z) end, centred on its cross-section, or None, reason). None when the container stands
        upright (the normal place is right) or when the object's resting centroid would sit above the container's
        cross-section (a standing mustard bottle next to a flat raisin box)."""
        c, s = self.cfg, self.state
        db, ob = s.boxes.get(dest), s.boxes.get(obj)
        up = None if db is None else getattr(db, 'up', None)
        if ob is None or up is None or float(up[2]) > c.open_side_tilt:
            return None, ''
        a = np.array([float(up[0]), float(up[1])])
        if np.linalg.norm(a) < 0.5:
            return None, ''
        a /= np.linalg.norm(a)
        n = np.array([-a[1], a[0]])
        d = db.points[:, :2] - db.center[:2]
        t, sl = d @ a, d @ n
        tmax = float(t.max())
        end = t > tmax - 0.012  # the open end's cross-section: what the sideways prism continues
        z_end = db.points[end, 2]
        rest_cz = s.table_z + (float(ob.centroid[2]) - ob.bottom)  # held top-down: it lands in the same attitude
        if not float(z_end.min()) + 0.003 <= rest_cz <= float(z_end.max()) - 0.006:
            return None, (f'{obj}: {dest} lies on its side (open end toward {np.round(a, 2).tolist()}), but {obj}\'s '
                          f'centroid would rest at z {rest_cz:.3f}, outside its cross-section z '
                          f'{float(z_end.min()):.3f}-{float(z_end.max()):.3f}: placing on top (cannot score)')
        s_mid = (float(sl[end].min()) + float(sl[end].max())) / 2.0
        back = -float(((ob.points[:, :2] - ob.centroid[:2]) @ a).min())  # how far the object reaches toward dest
        r_obj = self.radius(obj)
        others = [(nm, b) for nm, b in s.boxes.items() if nm not in (obj, dest) and nm not in TABLE_NAMES]
        for extra in (0.0, 0.015, 0.03, 0.05):
            p = db.center[:2] + a * (tmax + back + c.open_side_gap + extra) + n * s_mid
            r = float(np.hypot(*p))
            if not c.ws_r[0] <= r <= c.rel_r[1]:
                continue
            if any(float(np.linalg.norm(p - b.center[:2])) < r_obj + self.radius(nm) + c.clearance for nm, b in others):
                continue
            return p, ''
        return None, f'{obj}: no reachable free spot past the open end of {dest}: placing on top (cannot score)'

    def place(self, obj: str, dest: str, in_container: bool = False, mode: str | None = None, pending: int = 0):
        """Into / onto ``dest``.
        ``in_container``: the goal is RoboLab's object_in_container (fix_spatial's open-side place).
        ``mode``/``pending``: 'in'/'on' per-object place condition and how many other objects of the stage still go
        to ``dest`` (fix_multi's shared-destination planner).
        v3 precedence (first that applies):
          1. shelf (fix_shelf): top out of reach -> covered level through the open front (exclusive; None falls
             through without the shelf transit args); reachable top -> raised transit args for whatever comes next
          2. container lying on its side, object_in_container (fix_spatial) -> on the table past its open end
          3. shared destination (fix_multi: mode in/on and another object goes / went there) -> footprint planner
             (a long tool is pre-turned along the container there, fix_tools' align_yaw)
          4. default (v2): the spot of the footprint farthest from what already lies there, a long tool turned
             along the container (fix_tools)
        v4: fix2_tools' deep_insert is not a step of its own; it is a release-height modifier, added between 2 and 3
        to the drop arguments of 3 and 4, only for non-shelf in-container goals into a deep (>= insert_min_depth),
        narrow (<= insert_max_w) container (never with shelf args, never for the open-side drop of 2).
        'center' goals (fix2_reset) never come here (SlotExpert.to_center); fix2_stack's resolved tower goals come
        here as plain 'place' goals (mode None) and take 4."""
        c, s = self.cfg, self.state
        dbox = s.boxes.get(dest)
        if dbox is None:
            self.log.append(f'{dest}: no box')
            return False
        shelf_kw = {}
        # 1. shelves
        if c.shelf_mode and self.is_shelf(dest):
            if dbox.top > s.table_z + c.shelf_reach_z:
                ok = yield from self.place_shelf_covered(obj, dest)
                if ok is not None:
                    if ok:
                        self.placed[dest] = self.placed.get(dest, 0) + 1
                    return ok
            else:  # its top from above, the transit raised so the hanging object clears it (cap table + 0.70)
                shelf_kw = dict(z_min=dbox.top + c.release_h + self.held_below() + 0.09,
                                cap=s.table_z + c.shelf_transit_hi)
        # 2. open side of a container lying on its side
        elif in_container and c.open_side_place:
            spot, why = self.open_side_spot(obj, dest)
            if why:
                self.log.append(why)
            if spot is not None:
                self.log.append(f'{obj}: {dest} lies on its side: centroid to [{spot[0]:.3f}, {spot[1]:.3f}] '
                                f'past its open end')
                ok = yield from self.drop(obj, spot, s.table_z, 'side', aim_centroid=True)
                if ok:
                    self.placed[dest] = self.placed.get(dest, 0) + 1
                return ok
        # fix2_tools: a tall object into a deep narrow container is lowered into it (deep_insert)
        if c.deep_insert and not shelf_kw and not (c.shelf_mode and self.is_shelf(dest)) \
                and (in_container or mode == 'in'):
            fl = self.insert_floor(obj, dbox)
            if fl is not None:
                shelf_kw = dict(shelf_kw, insert=fl)
        # 3. shared destination
        if c.multi_place and mode in ('in', 'on') and (pending > 0 or self.placed.get(dest, 0) > 0) \
                and obj in s.boxes:
            ok = yield from self.place_multi(obj, dest, mode, pending, **shelf_kw)
            if ok:
                self.placed[dest] = self.placed.get(dest, 0) + 1
            return ok
        # 4. default
        (u, lu), (v, lv) = dbox.horizontal_axes()
        sec = dbox.section(0.0)
        centre = sec[0] if (sec is not None and max(lu, lv) < 0.10) else dbox.center[:2]  # small base: its solid middle

        def inside(p, margin):
            d = np.asarray(p) - dbox.center[:2]
            return abs(float(d @ u[:2])) <= 0.5 * lu * margin and abs(float(d @ v[:2])) <= 0.5 * lv * margin

        occupied = [b.center[:2] for n, b in s.boxes.items()
                    if n not in (obj, dest) and n not in TABLE_NAMES and inside(b.center[:2], 1.0) and b.bottom > dbox.bottom - 0.01]
        target = centre
        if occupied and max(lu, lv) >= 0.10:
            # spread only as far as keeps the object's own footprint inside the container: a banana pushed to the
            # edge of a 16 cm bowl ends on the rim with its centroid outside the hull (no room: stack in the middle)
            r_obj = self.radius(obj)
            su = min(0.5 * c.place_area * lu, max(0.0, 0.5 * lu - r_obj - c.clearance))
            sv = min(0.5 * c.place_area * lv, max(0.0, 0.5 * lv - r_obj - c.clearance))
            best = -1.0
            for i in np.linspace(-1, 1, 9):
                for j in np.linspace(-1, 1, 9):
                    p = dbox.center[:2] + i * su * u[:2] + j * sv * v[:2]
                    clear = min(float(np.linalg.norm(p - o)) for o in occupied)
                    score = clear - 0.1 * float(np.linalg.norm(p - dbox.center[:2]))
                    if score > best:
                        best, target = score, p
        yaw = self.align_yaw(obj, dbox) if self.is_tool(obj) else 0.0
        ok = yield from self.drop(obj, target, dbox.top, 'place', aim_centroid=True, yaw=yaw, **shelf_kw)
        if ok:
            self.placed[dest] = self.placed.get(dest, 0) + 1
        return ok

    @staticmethod
    def rect_frame(points):
        """Minimum-area rectangle of a footprint (1 degree steps): (centre xy, u, v, length along u, along v).
        PCA axes of a square box (cubebox 0.171 x 0.170) are arbitrary; the min-area rectangle follows its sides."""
        xy = np.asarray(points, dtype=float)[:, :2]
        c0 = xy.mean(axis=0)
        d = xy - c0
        best = None
        for deg in range(90):
            a = math.radians(deg)
            u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
            pu, pv = d @ u, d @ v
            area = float(np.ptp(pu) * np.ptp(pv))
            if best is None or area < best[0] - 1e-9:
                best = (area, u, v, float(pu.min()), float(pu.max()), float(pv.min()), float(pv.max()))
        _, u, v, u0, u1, v0, v1 = best
        return c0 + u * (u0 + u1) / 2.0 + v * (v0 + v1) / 2.0, u, v, u1 - u0, v1 - v0

    def place_multi(self, obj: str, dest: str, mode: str, pending: int, **drop_kw):
        """Into / onto ``dest`` when several objects share it: the object's hull centroid goes where its outline (mesh
        points, as held now, optionally turned 90 deg) keeps the widest gap to the outlines of what already lies there.
        The first of several large objects goes to one side when the middle would leave no room for another like it.
        'in': the outline stays clearance inside the container's rectangle (and within place_area of the middle);
        'on': only the centroid must stay on_margin inside (RoboLab's object_on_top tests the centroid and support).
        v3: a long tool is first turned along the container (fix_tools' align_yaw) and planned with that outline;
        ``drop_kw`` passes the shelf transit overrides (fix_shelf) to drop()."""
        c, s = self.cfg, self.state
        dbox, ob = s.boxes[dest], s.boxes[obj]
        centre, u, v, lu, lv = self.rect_frame(dbox.points)
        cen = ob.centroid[:2]
        rel = ob.points[:, :2] - cen  # outline about the point that is aimed
        yaw0 = self.align_yaw(obj, dbox) if self.is_tool(obj) else 0.0
        if yaw0:
            rel = rel @ np.array([[math.cos(yaw0), -math.sin(yaw0)], [math.sin(yaw0), math.cos(yaw0)]]).T

        def frame(p):
            d = np.asarray(p)[:2] - centre
            return float(d @ u), float(d @ v)
        occupied = []
        for n, b in s.boxes.items():
            if n in (obj, dest) or n in TABLE_NAMES:
                continue
            x, y = frame(b.centroid)
            if abs(x) <= 0.5 * lu and abs(y) <= 0.5 * lv and b.bottom > dbox.bottom - 0.01:
                occupied.append((n, b, b.points[:, :2] - b.centroid[:2], b.centroid[:2]))

        fits = [True]  # 'in': the outline fits the container's rectangle on both axes (set by ranges())

        def ranges(r):
            pu, pv = r @ u, r @ v
            out = []
            for l, lo_s, hi_s in ((lu, float(pu.min()), float(pu.max())), (lv, float(pv.min()), float(pv.max()))):
                if mode == 'on':
                    lo, hi = -max(0.0, 0.5 * l - c.on_margin), max(0.0, 0.5 * l - c.on_margin)
                else:
                    cap = 0.5 * c.place_area * l
                    lo = max(-(0.5 * l - c.clearance) - lo_s, -cap)
                    hi = min(0.5 * l - c.clearance - hi_s, cap)
                    if lo > hi:  # longer than the room: centre the outline (a ladle across a pot)
                        lo = hi = float(np.clip(-(lo_s + hi_s) / 2.0, -cap, cap))
                        fits[0] = False
                out.append((lo, hi, l, lo_s, hi_s))
            return out

        def pair_gap(p, r, ro, co):  # gap between two outlines along the line through their aimed points
            d = co - p
            dist = float(np.linalg.norm(d))
            if dist < 1e-6:
                return -1.0
            dn = d / dist
            return dist - float((r @ dn).max()) - float((ro @ -dn).max())

        def gap_at(p, r):
            return min([1.0] + [pair_gap(p, r, ro, co) for _, _, ro, co in occupied])

        def best_spot(r):
            (ulo, uhi, *_), (vlo, vhi, *_) = ranges(r)
            best = None
            for x in np.linspace(ulo, uhi, 11):
                for y in np.linspace(vlo, vhi, 11):
                    p = centre + x * u + y * v
                    g = gap_at(p, r)
                    score = min(g, c.gap_cap) - 0.05 * float(np.hypot(x, y))
                    if best is None or score > best[0]:
                        best = (score, p, g)
            return best

        yaw = 0.0  # turn on top of yaw0
        if not occupied:
            target, gap = centre.copy(), 1.0
            rg = ranges(rel)
            if pending > 0 and (mode == 'on' or fits[0]):
                # first of several: if the middle leaves no room beside it for another object like it, push it to
                # the side (of the axis that frees the widest strip) nearer the robot. Not for an object longer than
                # the container (it lies across the rim wherever it goes)
                choice = None
                for ax, (lo, hi, l, lo_s, hi_s) in zip((u, v), rg):
                    w = hi_s - lo_s
                    edge = 0.0 if mode == 'on' else c.clearance
                    beside_mid = 0.5 * l - edge - max(hi_s, -lo_s)
                    for off, free in ((hi, 0.5 * l - edge + hi + lo_s), (lo, 0.5 * l - edge - lo - hi_s)):
                        if beside_mid < w and free > beside_mid + 0.02 and abs(off) > 0.01:
                            p = centre + off * ax
                            key = (round(free, 3), -float(np.hypot(*p)))
                            if choice is None or key > choice[0]:
                                choice = (key, p, off, free)
                if choice is not None:
                    target = choice[1]
                    self.log.append(f'{obj}: first of {pending + 1} for {dest}: to the side ({choice[2]:+.3f} m, '
                                    f'{choice[3]:.3f} m left free)')
        else:
            score, target, gap = best_spot(rel)
            if c.multi_turn and gap < 0.0 and not yaw0:  # v3: a tool already lined up with the container stays so
                # nowhere without overlap as held: try the outline turned 90 deg (the turn nearer the home wrist)
                home = getattr(self, 'home_rbase', None)
                cands = []
                for a in (math.pi / 2, -math.pi / 2):
                    rz = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
                    rz0 = np.array([[math.cos(a + yaw0), -math.sin(a + yaw0), 0.0],
                                    [math.sin(a + yaw0), math.cos(a + yaw0), 0.0], [0.0, 0.0, 1.0]])
                    w = rot_angle(home, rz0 @ self.cmd_rbase) if home is not None else abs(a + yaw0)
                    if w <= math.radians(c.rel_wrist_max):
                        cands.append((w, a, rz))
                if cands:
                    _, a, rz = min(cands, key=lambda t: t[0])
                    t_best = best_spot(rel @ rz[:2, :2].T)
                    if t_best[2] > gap + 0.01:
                        score, target, gap = t_best
                        yaw = a
        surface = dbox.top
        r_now = rel if not yaw else rel @ np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]).T
        for n, b, ro, co in occupied:  # never push the held object into one that sticks out above the surface
            if b.top > surface and pair_gap(target, r_now, ro, co) < 0.01:
                surface = b.top
        x, y = frame(target)
        self.log.append(f'{obj}: {mode} {dest} #{self.placed.get(dest, 0) + 1} at [{target[0]:.3f}, {target[1]:.3f}] '
                        f'(frame {x:+.3f}, {y:+.3f}; {len(occupied)} there, gap {min(gap, 1.0):.3f} m'
                        f'{f", turned {math.degrees(yaw):.0f} deg" if yaw else ""}'
                        f'{f", release over {surface:.3f}" if surface > dbox.top else ""})')
        return (yield from self.drop(obj, target, surface, 'place', aim_centroid=True, yaw=yaw0 + yaw, **drop_kw))

    def align_yaw(self, obj: str, dbox: Box) -> float:
        """For a long held tool (a 36 cm hammer, a 35 x 25 cm bin): the turn about the vertical that lays its long
        axis along the container's long axis, or along its diagonal when it is longer than that; 0 when it fits
        across anyway or the wrist would turn more than rel_wrist_max from home."""
        c, s = self.cfg, self.state
        ob = s.boxes.get(obj)
        if not c.tool_align or ob is None:
            return 0.0
        (_, sn), (ol, ln) = ob.horizontal_axes()
        (du, lu), (dl, ll) = dbox.horizontal_axes()
        if ln < 0.85 * lu or ln < 1.4 * sn or ln < 0.12:
            return 0.0  # fits across, or not elongated (a drill's 18 x 20 cm footprint gains nothing from a turn)
        want = [dl]
        if ln > 0.9 * ll:
            want = [dl * ll + du * lu, dl * ll - du * lu]
        want = max(want, key=lambda w: abs(float(w[:2] @ ol[:2])) / (np.linalg.norm(w[:2]) or 1.0))
        a0 = math.atan2(want[1], want[0]) - math.atan2(ol[1], ol[0])
        home = getattr(self, 'home_rbase', None)

        def wrist(a):
            if home is None or self.cmd_rbase is None:
                return abs(a)
            ca, sa = math.cos(a), math.sin(a)
            return rot_angle(home, np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]]) @ self.cmd_rbase)
        best = None
        for k in range(-2, 3):  # the long axis is a line: a0 + k*pi all lay it the same way
            a = a0 + k * math.pi
            if abs(a) > math.pi:
                continue
            if best is None or wrist(a) < wrist(best):
                best = a
        if best is None or wrist(best) > math.radians(c.rel_wrist_max):
            return 0.0
        if abs(best) > math.radians(5):
            self.log.append(f'{obj}: turned {math.degrees(best):.0f} deg to lie along the container')
        return best if abs(best) > math.radians(5) else 0.0

    def radius(self, name: str) -> float:
        b = self.state.boxes.get(name)
        return 0.03 if b is None else 0.5 * float(np.hypot(*[a[1] for a in b.horizontal_axes()]))

    def rel_frame(self, obj: str, ref: str):
        """(offset, apex) for relative goals: ``offset`` = the held object's origin minus its bbox centre (xy, at its
        current yaw; the spot searches place the bbox centre), ``apex`` = the reference's origin xy, the point
        RoboLab's 45 degree cone starts from. Bbox centres when origins are unknown or Config.rel_use_origin is off."""
        c, s = self.cfg, self.state
        ob, rb = s.boxes.get(obj), s.boxes[ref]
        off, apex = np.zeros(2), rb.center[:2].copy()
        if c.rel_use_origin:
            o = None if ob is None else getattr(ob, 'origin', None)
            if o is not None and float(np.linalg.norm(o[:2] - ob.center[:2])) <= c.rel_origin_max:
                off = np.asarray(o[:2], dtype=float) - ob.center[:2]
            o = getattr(rb, 'origin', None)
            if o is not None and float(np.linalg.norm(o[:2] - rb.center[:2])) <= c.rel_origin_max:
                apex = np.asarray(o[:2], dtype=float).copy()
        return off, apex

    def free_spot(self, obj: str, near, avoid: str | None = None, want_dir=None, ref: str | None = None):
        """A reachable table spot for ``obj`` clear of every other object; nearest to ``near`` (or, with
        ``want_dir``, on that side of ``ref``)."""
        c, s = self.cfg, self.state
        r_obj = self.radius(obj)
        others = [(n, b) for n, b in s.boxes.items() if n not in (obj,) and n not in TABLE_NAMES]
        off, apex = self.rel_frame(obj, ref) if want_dir is not None else (np.zeros(2), None)
        best, best_cost = None, 1e9
        for x in np.arange(c.ws_x[0], c.ws_x[1] + 1e-9, 0.02):
            for y in np.arange(c.ws_y[0], c.ws_y[1] + 1e-9, 0.02):
                p = np.array([x, y])
                if not c.ws_r[0] <= float(np.hypot(x, y)) <= c.ws_r[1]:
                    continue
                ok = True
                for n, b in others:
                    if np.linalg.norm(p - b.center[:2]) < r_obj + self.radius(n) + c.clearance:
                        ok = False
                        break
                if not ok:
                    continue
                if want_dir is not None:
                    rel = p + off - apex
                    along = float(np.dot(rel, want_dir))
                    across = float(abs(rel[0] * want_dir[1] - rel[1] * want_dir[0]))
                    if along <= 0 or across > 0.6 * along:  # inside RoboLab's 45 degree cone, with margin
                        continue
                    cost = along + 2.0 * across
                else:
                    cost = float(np.linalg.norm(p - np.asarray(near)[:2]))
                if cost < best_cost:
                    best, best_cost = p, cost
        return best

    def to_table(self, obj: str, avoid: str | None):
        s = self.state
        near = s.boxes[avoid].center[:2] if avoid in s.boxes else s.boxes[obj].center[:2]
        spot = self.free_spot(obj, near, avoid)
        if spot is None:
            self.log.append(f'{obj}: no free table spot')
            return False
        return (yield from self.drop(obj, spot, s.table_z, 'table'))

    def to_center(self, obj: str):
        """fix2_reset: put ``obj``'s bbox centre (RoboLab's get_centroid) on the table's bbox centre. The exact centre
        when no other object is near; else the nearest free spot within center_tol; else the centre anyway."""
        c, s = self.cfg, self.state
        tc = getattr(s, 'table_center', None)
        if tc is None:
            self.log.append(f'{obj}: table centre unknown, any free spot')
            return (yield from self.to_table(obj, None))
        tc = np.asarray(tc, dtype=float)[:2]
        r_obj = self.radius(obj)
        others = [(n, b) for n, b in s.boxes.items() if n != obj and n not in TABLE_NAMES and b.top > s.table_z]

        def free(p):
            return all(np.linalg.norm(p - b.center[:2]) >= r_obj + self.radius(n) + c.clearance for n, b in others)

        spot = tc if free(tc) else None
        if spot is None:
            g = np.arange(-c.center_tol, c.center_tol + 1e-9, 0.005)
            cands = sorted((np.array([tc[0] + dx, tc[1] + dy]) for dx in g for dy in g if np.hypot(dx, dy) <= c.center_tol),
                           key=lambda p: float(np.linalg.norm(p - tc)))
            spot = next((p for p in cands if free(p)), None)
        if spot is None:
            spot = tc
            self.log.append(f'{obj}: table centre crowded, placing at the centre anyway')
        self.log.append(f'{obj}: centre spot [{spot[0]:.3f}, {spot[1]:.3f}] (table centre [{tc[0]:.3f}, {tc[1]:.3f}], '
                        f'r={float(np.hypot(*spot)):.3f})')
        return (yield from self.drop(obj, spot, s.table_z, 'center'))

    def beside(self, obj: str, ref: str, direction):
        s = self.state
        if ref not in s.boxes:
            self.log.append(f'{ref}: no box')
            return False
        spot = self.free_spot(obj, None, want_dir=np.asarray(direction, dtype=float), ref=ref)
        top = s.table_z
        yaw = 0.0
        if spot is None:
            spot, on_ref = self.rel_spot(obj, ref, np.asarray(direction, dtype=float))
            if spot is None and self.cfg.rel_turn:
                spot, yaw = self.turned_spot(obj, ref, np.asarray(direction, dtype=float))
                on_ref = False
            if spot is None:
                self.log.append(f'{obj}: no free spot {direction} of {ref}')
                return False
            if on_ref:
                top = max(top, s.boxes[ref].top)
            self.log.append(f'{obj}: fallback spot [{spot[0]:.3f}, {spot[1]:.3f}] {direction} of {ref}'
                            f' r={float(np.hypot(*spot)):.3f}{" on its rim" if on_ref else ""}'
                            f'{f" turned {math.degrees(yaw):.0f} deg" if yaw else ""}')
        else:
            self.log.append(f'{obj}: spot [{spot[0]:.3f}, {spot[1]:.3f}] {direction} of {ref}')
        ok = yield from self.drop(obj, spot, top, 'beside', yaw=yaw)
        s = self.state
        if obj in s.boxes and ref in s.boxes:  # what RoboLab will see (origins when known): for the logs only
            o, r = s.boxes[obj], s.boxes[ref]
            po = o.origin if getattr(o, 'origin', None) is not None else o.center
            pr = r.origin if getattr(r, 'origin', None) is not None else r.center
            v = (po - pr)[:2]
            d = np.asarray(direction, dtype=float)
            along, across = float(v @ d), float(abs(v[0] * d[1] - v[1] * d[0]))
            self.log.append(f'{obj}: after release along {along:.3f} across {across:.3f} '
                            f'({"in" if along > 0 and across <= along else "OUT of"} the 45 deg cone)')
        return ok

    def rel_spot(self, obj: str, ref: str, want_dir):
        """free_spot()'s fallback for a relative goal: (spot, rests on ref) or (None, False). Oriented footprints,
        reach out to rel_r, cone rel_cone; failing that, a flat ref may be overlapped (the origin stays in the cone)."""
        c, s = self.cfg, self.state
        rb = s.boxes[ref]
        others = [n for n in s.boxes if n != obj and n not in TABLE_NAMES]
        axes = {n: s.boxes[n].horizontal_axes() for n in others + [obj] if n in s.boxes}

        def sup(n, u):  # half-extent of n's footprint along unit u (oriented box, not a circle)
            return 0.03 if n not in axes else 0.5 * sum(abs(float(a[:2] @ u)) * e for a, e in axes[n])
        tb = next((s.boxes[n] for n in TABLE_NAMES if n in s.boxes), None)
        xs, ys = np.arange(0.15, 0.85 + 1e-9, 0.01), np.arange(c.ws_y[0], c.ws_y[1] + 1e-9, 0.01)
        off, apex = self.rel_frame(obj, ref)
        floor0 = 0.5 * sup(ref, want_dir)
        passes = [(False, 0.0), (True, floor0)]
        if c.rel_on_ref_relax and c.rel_on_ref_along < floor0:  # relaxed only after the default found nothing
            passes.append((True, c.rel_on_ref_along))
        for allow_on_ref, floor in passes:
            if allow_on_ref and rb.height > c.rel_flat:
                break
            best, best_cost = None, 1e9
            for x in xs:
                for y in ys:
                    p = np.array([x, y])
                    r = float(np.hypot(x, y))
                    if not c.rel_r[0] <= r <= c.rel_r[1]:
                        continue
                    if tb is not None and not (tb.points[:, 0].min() + 0.05 <= x <= tb.points[:, 0].max() - 0.05
                                               and tb.points[:, 1].min() + 0.05 <= y <= tb.points[:, 1].max() - 0.05):
                        continue
                    rel = p + off - apex
                    along = float(np.dot(rel, want_dir))
                    across = float(abs(rel[0] * want_dir[1] - rel[1] * want_dir[0]))
                    if along <= 0 or across > c.rel_cone * along:
                        continue
                    ok, overlap = True, 0.0
                    for n in others:
                        d = p - s.boxes[n].center[:2]
                        dist = float(np.linalg.norm(d))
                        u = d / max(dist, 1e-6)
                        gap = dist - sup(n, u) - sup(obj, u) - c.rel_clearance
                        if gap >= 0:
                            continue
                        if allow_on_ref and n == ref:
                            overlap = -gap
                            continue
                        ok = False
                        break
                    if not ok:
                        continue
                    if allow_on_ref:  # least overlap, origin well past the ref's centre, little extra reach
                        if along < floor or r > c.rel_r[1] - 0.02:  # keep reach margin here
                            continue
                        cost = overlap + 1.0 * max(0.0, r - c.ws_r[1]) + 0.05 * across / along
                    else:
                        cost = along + 2.0 * across + 4.0 * max(0.0, r - c.ws_r[1]) + 4.0 * max(0.0, c.ws_r[0] - r)
                    if cost < best_cost:
                        best, best_cost = p, cost
            if best is not None:
                return best, allow_on_ref
        return None, False

    def turned_spot(self, obj: str, ref: str, want_dir):
        """rel_spot()'s last resort: (spot, yaw). The held object may be turned (``yaw`` about the vertical, at most 90
        degrees) so its long side lies across the way to ``ref``; clearance is tested on the mesh outlines (separating
        axis along the centre line: hull supports, not bboxes), and the turned outline must lie on the table top.
        (None, 0.0) if there is none."""
        c, s = self.cfg, self.state
        if obj not in s.boxes or ref not in s.boxes:
            return None, 0.0
        n_ang = 72  # 5 degree bins
        angs = np.arange(n_ang) * (2 * math.pi / n_ang)
        dirs = np.stack([np.cos(angs), np.sin(angs)], axis=1)

        def sup_table(b):  # hull support of b's outline (about its bbox centre) per direction bin
            return (((b.points[:, :2] - b.center[:2]) @ dirs.T).max(axis=0) if len(b.points) else np.full(n_ang, 0.03))
        others = [n for n in s.boxes if n != obj and n not in TABLE_NAMES]
        sups = {n: sup_table(s.boxes[n]) for n in others}
        sup_obj = sup_table(s.boxes[obj])
        rb = s.boxes[ref]
        tb = next((s.boxes[n] for n in TABLE_NAMES if n in s.boxes), None)
        if tb is not None:
            lo, hi = tb.points[:, :2].min(axis=0), tb.points[:, :2].max(axis=0)
        else:
            lo, hi = np.array([-1.0, c.ws_y[0]]), np.array([2.0, c.ws_y[1]])
        home = getattr(self, 'home_rbase', None)
        off0, apex = self.rel_frame(obj, ref)

        def wrist(a):  # how far the turned hand is from the home wrist (a turn past +-90 deg is the same footprint)
            if home is None or self.cmd_rbase is None:
                return abs(a)
            ca, sa = math.cos(a), math.sin(a)
            return rot_angle(home, np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]]) @ self.cmd_rbase)
        best, best_yaw, best_cost = None, 0.0, 1e9
        for k in range(-18, 19, 3):  # yaw -90..90 in 15 degree steps (the object's outline turns with the hand)
            yaw = math.radians(5 * k)
            if k == -18 and wrist(yaw) >= wrist(-yaw):
                continue  # +-90 give the same footprint: keep the one nearer home
            if k == 18 and wrist(yaw) > wrist(-yaw):
                continue
            if wrist(yaw) > math.radians(c.rel_wrist_max):
                continue  # keep the last joint well inside its range
            shift = k  # bins of 5 degrees
            cy_, sy_ = math.cos(yaw), math.sin(yaw)
            off = np.array([cy_ * off0[0] - sy_ * off0[1], sy_ * off0[0] + cy_ * off0[1]])  # origin turns with it

            def so(i):  # the turned object's support toward direction bin i
                return sup_obj[(i - shift) % n_ang]
            hx = max(so(0), so(n_ang // 2)); hy = max(so(n_ang // 4), so(3 * n_ang // 4))
            for x in np.arange(0.15, 0.85 + 1e-9, 0.01):
                if not lo[0] + hx + c.rel_edge <= x <= hi[0] - hx - c.rel_edge:
                    continue
                for y in np.arange(c.ws_y[0], c.ws_y[1] + 1e-9, 0.01):
                    if not lo[1] + hy + c.rel_edge <= y <= hi[1] - hy - c.rel_edge:
                        continue  # the turned outline stays on the table top
                    p = np.array([x, y])
                    r = float(np.hypot(x, y))
                    if not c.rel_r[0] <= r <= c.rel_r[1]:
                        continue
                    rel = p + off - apex
                    along = float(np.dot(rel, want_dir))
                    acr =float(abs(rel[0] * want_dir[1] - rel[1] * want_dir[0]))
                    if along <= 0 or acr > c.rel_cone * along:
                        continue
                    cost = along + 2.0 * acr + 4.0 * max(0.0, r - c.ws_r[1]) + 4.0 * max(0.0, c.ws_r[0] - r) \
                        + 0.02 * abs(k) / 3
                    if cost >= best_cost:
                        continue
                    ok = True
                    for n in others:
                        dv = p - s.boxes[n].center[:2]
                        dist = float(np.linalg.norm(dv))
                        i = int(round(math.atan2(dv[1], dv[0]) / (2 * math.pi / n_ang))) % n_ang  # n -> p
                        if dist - sups[n][i] - so((i + n_ang // 2) % n_ang) - c.rel_clearance < 0:
                            ok = False
                            break
                    if ok:
                        best, best_yaw, best_cost = p, yaw, cost
        return (best, best_yaw) if best is not None else (None, 0.0)

    # -- order-agnostic towers (fix2_stack)
    def towers(self) -> list[list[str]]:
        """Towers (bottom -> top, 2+ objects) among the order-agnostic stack objects, from the current poses."""
        c, boxes = self.cfg, self.state.boxes
        names = [n for n in self.stack_objs if n in boxes and n != self.held]

        def on(a, b):  # a rests on b
            ba, bb = boxes[a], boxes[b]
            if abs(ba.bottom - bb.top) > c.stack_z_tol:
                return False
            side = min(min(e for _, e in ba.horizontal_axes()), min(e for _, e in bb.horizontal_axes()))
            return float(np.linalg.norm(ba.center[:2] - bb.center[:2])) < c.stack_xy_frac * side

        below = {}
        for a in names:
            under = [b for b in names if b != a and on(a, b)]
            if under:
                below[a] = max(under, key=lambda b: boxes[b].top)
        out = []
        for top in names:
            if top in below.values() or top not in below:
                continue  # not the top of a tower
            t, seen = [top], {top}
            while t[-1] in below and below[t[-1]] not in seen:
                t.append(below[t[-1]])
                seen.add(t[-1])
            out.append(t[::-1])
        return out

    def stack_resolve(self, goal: Goal):
        """An order-agnostic stack goal against the towers standing now: None when its chain already stands
        (or cannot be helped without taking a tower apart), else the goal to do (the next chain object not in the
        tower onto the tower's top; the goal unchanged when no tower holds a chain object)."""
        chain = list(goal.stack)
        best, key = None, (0, 0)
        for t in self.towers():
            k = (len(set(chain) & set(t)), len(t))
            if k > key:
                best, key = t, k
        if best is None:
            return goal
        if set(chain) <= set(best):
            idx = sorted(best.index(o) for o in chain)
            note = '' if idx[-1] - idx[0] == len(idx) - 1 else ' (not next to each other: left as it is)'
            self.log.append(f'{goal.obj}: {"+".join(chain)} already stacked in {"/".join(best)}{note}')
            return None
        nxt = next(o for o in [goal.obj, goal.dest] + chain if o not in best)
        g = Goal(nxt, 'place', best[-1], stack=goal.stack)
        if (g.obj, g.dest) != (goal.obj, goal.dest):
            self.log.append(f'{goal.obj} on {goal.dest}: tower {"/".join(best)} stands, {nxt} onto {best[-1]} instead')
        return g

    def order(self, goals: list[Goal]) -> list[Goal]:
        tcp = self.cmd_tcp
        return sorted(goals, key=lambda g: float(np.linalg.norm(self.state.boxes[g.obj].center[:2] - tcp[:2]))
                      if g.obj in self.state.boxes else 1e9)

    def counted(self, obj: str):
        """Whether RoboLab counts ``obj``'s chain as done: True / False, or None when unknown (no per-object progress
        from the driver, or the task's chains are not named after their objects)."""
        if obj in self.counted_objs:
            return True
        return False if obj in self.tracked_objs else None

    def await_counted(self, obj: str, progress0):
        """After a place: wait (at most verify_steps) for RoboLab to count the object. True / False / None (unknown).
        Without per-object flags, a rise of the subtask score stands in (one-stage plans only)."""
        for i in range(self.cfg.verify_steps + 1):
            c = self.counted(obj)
            if c is None:
                p = getattr(self.state, 'progress', None)
                if p is None or progress0 is None:
                    return None
                c = p > progress0 + 1e-6
            if c:
                return True
            if i < self.cfg.verify_steps:
                yield from self.wait(1, f'verify {obj}')
        return False

    def _cycle_left(self, key) -> bool:
        cap = self.cfg.max_goal_cycles
        if cap and self.cycles.get(key, 0) >= cap:
            self.log.append(f'{key[0]}: {cap} pick-and-place cycles used, giving up')
            return False
        self.cycles[key] = self.cycles.get(key, 0) + 1
        return True

    def attempt(self, goal: Goal, stage: Stage, verify: bool):
        """One go at a goal: pick, then lift / move / place; True when it is done (and, if verified, counted).
        A tool lost before its release (drop() -> False with last_lost) is picked up again at once, at most
        tool_repick times per object over the episode (fix_tools); every other failure is left to run()'s revisit
        pass (fix_multi). Each pick counts against max_goal_cycles."""
        c = self.cfg
        self.shelf_goal = bool(c.shelf_mode and goal.kind == 'place' and self.is_shelf(goal.dest))
        key = (goal.obj, goal.kind, goal.dest)
        while True:
            if not self._cycle_left(key):
                return False
            progress0 = getattr(self.state, 'progress', None)
            self.last_lost = False
            ok = yield from self.pick(goal.obj)
            if not ok:
                return False
            if goal.kind == 'lift':
                yield from self.move(self.cmd_tcp + [0, 0, 0.10], self.cmd_rbase, c.speed_slow, f'lift {goal.obj}:hold', settle=False)
                return True
            if goal.kind == 'table':
                ok = yield from self.to_table(goal.obj, goal.dest)
            elif goal.kind == 'center':
                ok = yield from self.to_center(goal.obj)
            elif goal.kind == 'rel':
                ok = yield from self.beside(goal.obj, goal.dest, goal.direction)
            else:
                pending = sum(1 for g in stage.goals if g.kind == 'place' and g.dest == goal.dest and g.obj != goal.obj
                              and g.obj not in self.goals_done and g.obj not in self.hopeless)
                ok = yield from self.place(goal.obj, goal.dest, in_container=goal.pred == 'object_in_container',
                                           mode=goal.mode, pending=pending)
                if ok and verify:
                    counted = yield from self.await_counted(goal.obj, progress0)
                    if counted is False:
                        o = self.state.boxes.get(goal.obj)
                        self.log.append(f'{goal.obj}: placed but not counted (centroid '
                                        f'{np.round(o.centroid, 3).tolist() if o is not None else None}), will retry')
                        ok = False
            if ok:
                return True
            if self.held is not None:  # a place that gave up with the object still in hand (no spot): v2 kept it
                return False
            if self.last_lost and self.is_tool(goal.obj) and self.repicks.get(key, 0) < c.tool_repick:
                self.repicks[key] = self.repicks.get(key, 0) + 1
                self.log.append(f'{goal.obj}: re-pick {self.repicks[key]} after the loss')
                continue
            return False

    def run(self):
        """The episode. First ``next()`` must be preceded by setting ``self.state`` (the reset frame)."""
        s = self.state
        c = self.cfg
        self.cmd_rbase = self.r_base(s.eef_rot)
        self.home_rbase = self.cmd_rbase.copy()
        self.cmd_tcp = self.tcp_of(s.eef_pos, s.eef_rot)
        self.goals_done = set()
        try:
            for stage in self.stages:
                need = len(stage.goals) if stage.logical == 'all' else (1 if stage.logical == 'any' else (stage.k or 1))
                done = 0
                goals = stage.goals
                if self.pre_done:  # fix2_reset: goals that already held at reset count, and are left alone
                    held = [g for g in goals if g.obj in self.pre_done]
                    goals = [g for g in goals if g.obj not in self.pre_done]
                    done = len(held)
                    for g in held:
                        self.goals_done.add(g.obj)
                    self.log.append(f'already done at reset: {sorted(g.obj for g in held)}')
                # verify only where RoboLab's progress maps onto the goals one to one: one stage, per-object chains
                verify = c.verify_place and len(self.stages) == 1
                failed = []
                for goal in self.order(goals):
                    if done >= need:
                        break
                    if c.stack_tower and goal.stack:
                        goal = self.stack_resolve(goal)
                        if goal is None:
                            done += 1
                            continue
                    ok = yield from self.attempt(goal, stage, verify and goal.kind == 'place' and goal.mode in ('in', 'on'))
                    if ok:
                        done += 1
                        self.goals_done.add(goal.obj)
                    else:
                        failed.append(goal)
                for p in range(c.revisit_passes):
                    retry = [g for g in failed if g.obj not in self.hopeless]
                    if done >= need or not retry:
                        break
                    failed = []
                    for goal in self.order(retry):
                        if done >= need:
                            break
                        left = getattr(self.state, 'steps_left', None)
                        if left is not None and left < c.revisit_min_steps:
                            self.log.append(f'revisit stopped: {left} steps left')
                            break
                        if goal.kind == 'place' and self.counted(goal.obj):
                            self.log.append(f'{goal.obj}: counted meanwhile')
                            done += 1
                            self.goals_done.add(goal.obj)
                            continue
                        if c.stack_tower and goal.stack:
                            goal = self.stack_resolve(goal)
                            if goal is None:
                                done += 1
                                continue
                        self.log.append(f'{goal.obj}: revisit {p + 1}')
                        ok = yield from self.attempt(goal, stage, verify and goal.kind == 'place' and goal.mode in ('in', 'on'))
                        if ok:
                            done += 1
                            self.goals_done.add(goal.obj)
                        else:
                            failed.append(goal)
            self.log.append('plan finished')
            yield from self.wait(self.cfg.end_hold_steps, 'hold')  # let RoboLab's success check fire, then stop
        except EpisodeOver:
            return

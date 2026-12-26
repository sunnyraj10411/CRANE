"""Gripper directions worked out from the arm itself, shared by the action files.

The translator's tipped_axis tips the taught straight-down pose, which on this arm leans a few
degrees from true vertical, so for strongly tilted directions it asks for ones the arm cannot
make, more and more away from about +15 deg. These start instead from true vertical (the axis
the base turns about) and tip it about the axis the wrist really bends around.
"""
import math

import numpy as np

from translator import Result


def _rot(axis, deg, v):
    axis = axis / np.linalg.norm(axis)
    th = math.radians(deg)
    return (v * math.cos(th) + np.cross(axis, v) * math.sin(th)
            + axis * (axis @ v) * (1 - math.cos(th)))


def _bend_pose(tr, p, q_seed):
    """Joints with the jaw tips at (or very near) p, gripper direction free: only used to
    read the wrist's bend axis there, which depends on where the base is turned."""
    k, R_t = tr._down_axis(p[0], p[1])[0], tr.target_R(p[0], p[1])
    seeds = [np.asarray(q_seed, float)]
    s = np.array(tr.ready_q, float)
    s[0] = tr.ready_q[0] + math.degrees(math.atan2(p[1], p[0]))
    seeds.append(s)
    best = None
    for seed in seeds:
        q, err, _ = tr._solve(seed, p, R_t, 0.0)          # position only
        if best is None or err < best[1]:
            best = (q, err)
    return best[0] if best and best[1] < 0.02 else None


def arm_tipped_axis(tr, p, deg, q_seed=None):
    """(k, direction): the gripper pointing deg degrees from straight down toward outward at
    the jaw tip position p. Straight down is TRUE vertical (the axis the base turns about,
    from the arm's own model), tipped about the axis the wrist actually bends around there,
    so the direction always lies in the plane the gripper can swing in, the same at every
    angle. (The taught straight-down pose leans a few degrees on this arm; directions built
    from it asked for poses the arm cannot make, more and more away from about +15 deg.)
    Falls back to the translator's tipped_axis if no pose near p is found."""
    p = np.asarray(p, float)
    q_seed = tr.joints()[0] if q_seed is None else q_seed
    k, _ = tr._down_axis(p[0], p[1])
    q = _bend_pose(tr, p, q_seed)
    if q is None:
        return tr.tipped_axis(p[0], p[1], deg)
    a1 = tr.fk(q)[:3, k]
    q2 = np.asarray(q, float).copy()
    q2[3] += 1.0                                   # bend the wrist a little: its bend axis
    axis = np.cross(a1, tr.fk(q2)[:3, k])
    if np.linalg.norm(axis) < 1e-9:
        return tr.tipped_axis(p[0], p[1], deg)
    axis /= np.linalg.norm(axis)
    down = np.array([0.0, 0.0, -1.0])
    v0 = down - (down @ axis) * axis               # true vertical, in the wrist's bend plane
    v0 /= np.linalg.norm(v0)
    if deg == 0:
        return k, v0
    out = np.array([p[0], p[1], 0.0])
    out /= max(np.linalg.norm(out), 1e-9)
    want = 1.0 if deg >= 0 else -1.0
    for sign in (1.0, -1.0):
        v = _rot(axis, sign * abs(deg), v0)
        if (v @ out) * want > 0:
            return k, v / np.linalg.norm(v)
    return k, v0


def arm_tilt(tr, q=None):
    """How far the gripper points from the arm's own straight down at its jaw tips (deg,
    + outward), measured the same way arm_tipped_axis tips it."""
    q = tr.joints()[0] if q is None else np.asarray(q, float)
    p = tr.fk(q)[:3, 3]
    k, down = arm_tipped_axis(tr, p, 0, q)
    a = tr.fk(q)[:3, k]
    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(a @ down)))))
    out = np.array([p[0], p[1], 0.0])
    return ang if a @ out >= down @ out else -ang


def point(tr, deg):
    """Turn the gripper to deg (arm_tipped_axis) with the jaw tips staying put. Result."""
    q, _ = tr.joints()
    p = tr.fk(q)[:3, 3].copy()
    k, a = arm_tipped_axis(tr, p, deg, q)
    if math.degrees(math.acos(max(-1.0, min(1.0, float(tr.fk(q)[:3, k] @ a))))) <= 3:
        return Result(True, "", p.tolist())
    q_end = tr.solve_axis_any(q, p, a, k)
    if q_end is None:
        return Result(False, f"cannot point the gripper {deg:.0f} deg from straight down here (out of "
                      "the arm's reach with that direction)", p.tolist())
    plan, why = tr._turn_to(q, a, k, q_end=q_end)
    if plan is None:
        plan, why = tr.joint_path(q, q_end, pick=True)
        if plan is None:
            return Result(False, f"cannot turn the gripper to that direction here: {why}", p.tolist())
    why = tr._execute(np.array(plan), speed=0.02)
    return Result(not why, why or "", tr.where()["xyz"])

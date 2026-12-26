"""Rub: holding the tool (e.g. the duster), at the marked spot lower it to the demo's contact
height, stroke back and forth across the jaws (level, along the surface), come back to the middle and lift back up.

When the straight-down lowering with the marked tilt is out of the arm's reach (e.g. close to
the base), the tilt may change on the way down: it tries the nearest tilts that reach the
contact point (up to 30 deg off). The strokes keep whatever direction the gripper ends up in,
and change the tilt a little too if they must.
"""
import numpy as np

from translator import Result
from arm_geometry import arm_tipped_axis, arm_tilt

TILT_STEPS = (0, 5, -5, 10, -10, 15, -15, 20, -20, 30, -30)


def _move(tr, q, P, prefer_t, speed):
    """To jaw-tip position P: a straight line keeping the direction if possible, else a checked
    joint move with the tilt as near prefer_t as works. (why, tilt used or None)."""
    k, a = tr._axis(q)
    plan, _ = tr._axis_line(q, P, a, k)
    if plan is not None:
        return tr._execute(np.array(plan), speed=speed), None
    last = "out of the arm's reach there with any nearby tilt"
    for dt in TILT_STEPS:
        t = prefer_t + dt
        if t < 0 or t > 90:
            continue
        k2, a2 = arm_tipped_axis(tr, P, t, q)
        q2 = tr.solve_axis_any(q, P, a2, k2)
        if q2 is None:
            continue
        plan, why = tr.joint_path(q, q2, pick=True)
        if plan is None:
            last = why
            continue
        return tr._execute(np.array(plan), speed=speed), t
    return last, None


def rub(tr, spot, tilt, contact_z, stroke, strokes):
    """At the marked spot (x, y, z) and tilt: lower the tool to contact_z (m, absolute), stroke
    +-stroke (m) across the jaws `strokes` times, back to the middle, lift back to the spot's
    height. Result."""
    x, y, z = spot
    r = tr.move_to(x, y, z)
    if not r.ok:
        return r
    tr.orient(tilt)
    q = tr.joints()[0]
    p = tr.fk(q)[:3, 3].copy()
    t0 = arm_tilt(tr, q)
    c = np.array([p[0], p[1], contact_z])
    why, t_used = _move(tr, q, c, t0, 0.015)                 # 1) down
    note = f" (tilt changed to {t_used:.0f} deg to reach down)" if t_used is not None else ""
    if why:
        return Result(False, f"cannot lower to the rubbing height here ({why}){note}", tr.where()["xyz"])
    q = tr.joints()[0]
    c = tr.fk(q)[:3, 3].copy()                               # where it really got to
    ac, _ = tr.jaw_axes(q)
    ac = np.array([ac[0], ac[1], 0.0])                        # stroke level along the surface:
    if np.linalg.norm(ac) < 0.3:                             # a tilted gripper tips the jaw axis
        return Result(False, "cannot stroke here: the jaws' axis points up and down", tr.where()["xyz"])
    ac /= np.linalg.norm(ac)
    t_now = arm_tilt(tr, q)
    done, cut = 0, ""
    for _ in range(strokes):                                 # 2) strokes
        for side in (1, -1):
            w, _ = _move(tr, tr.joints()[0], c + ac * stroke * side, t_now, 0.03)
            if w:
                cut = f" (stroke stopped: {w})"
                break
        else:
            done += 1
            continue
        break
    _move(tr, tr.joints()[0], c, t_now, 0.03)                # 3) back to the middle
    w, _ = _move(tr, tr.joints()[0], p, t0, 0.02)            # 4) up
    if w:
        tr.move_to(p[0], p[1], p[2])
    return Result(done > 0, f"rubbed: {done} of {strokes} strokes of +-{stroke*100:.1f} cm{note}{cut}",
                  tr.where()["xyz"])

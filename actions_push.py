"""Push (press a button): with the button lined up on the push demo's box, close the jaws, go
straight DOWN (vertically, whatever the gripper's tilt) the demo's distance (push_cm), keeping the
gripper's direction, then straight back up to where it started. It stops early if the jaws
meet resistance (a touch or the load stop), and never lets the jaw tips go lower than SAFE_CM
above the recorded surface.

Taught with: teach_demo.py --action push --object NAME --distance 10 --push-cm 6
Older demos without push_cm push their start distance (distance_cm).
"""
import numpy as np

from translator import Result

SAFE_CM = 0.5       # the jaw tips never go lower than this above the recorded surface


def push_cm(d):
    """The demo's push distance (cm)."""
    return float(d.get("push_cm", d.get("distance_cm", 3.0)))


def push(tr, dist):
    """Close the jaws, straight down dist metres (or less: resistance, the safe height above
    the surface, the arm's reach), keeping the gripper's direction, straight back up. Result."""
    q, g = tr.joints()
    if g > tr.s["gripper_closed"] + 5:
        tr.set_gripper(tr.s["gripper_closed"], seconds=0.6)
    q, _ = tr.joints()
    p = tr.fk(q)[:3, 3].copy()
    k, a = tr._axis(q)
    down = np.array([0.0, 0.0, -1.0])
    go, note = dist, ""
    f = tr.floor_z(p[0], p[1])
    if f is not None and p[2] - dist < f + SAFE_CM / 100:   # never below SAFE_CM over the surface
        go = max(0.0, p[2] - (f + SAFE_CM / 100))
        note = f" (only {go*100:.1f} of {dist*100:.1f} cm: the surface is that close)"
    if go < 0.003:
        return Result(False, "too close to the surface to push here: go up first", p.tolist())
    plan, _ = tr._axis_line(q, p + down * go, a, k)
    if plan is None:
        best = 0.0
        for s_ in np.arange(0.005, go + 1e-9, 0.005):
            if tr._axis_line(q, p + down * s_, a, k)[0] is None:
                break
            best = s_
        if best < 0.005:
            return Result(False, "cannot move straight down here", p.tolist())
        plan, _ = tr._axis_line(q, p + down * best, a, k)
        note = f" (could only go {best*100:.1f} of {dist*100:.1f} cm)"
    end = tr.fk(plan[-1])[:3, 3]
    why = tr._execute(np.array(plan), speed=0.015, contact_tol=tr.s["contact_tol"],
                      learn_deg=2.0, settle=False, contact_below=tr._contact_zone_top(p, end))
    went = float(p[2] - tr.where()["xyz"][2])
    if why and not (why.startswith("stopped: touched") or "collision" in why):
        how = f"stopped ({why})"
    elif why:
        how = "met resistance (pressed)"
    else:
        how = "went the full distance"
    q2 = tr.joints()[0]
    back, _ = tr._axis_line(q2, p, a, k)
    if back is not None:
        tr._execute(np.array(back), speed=0.02)
    return Result(True, f"pushed: went {went*100:.1f} cm straight down, {how}{note}; back up",
                  tr.where()["xyz"])

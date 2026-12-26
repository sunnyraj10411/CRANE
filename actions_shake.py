"""Shake: turn the held object upside down (wrist roll 180 deg), shake it up and down, turn it
back. For a bottle held from the side (a pepper or salt shaker): with the gripper near level,
turning the wrist roll turns the bottle over.

    shake {"times", "stroke_cm"}   holding something: lift to a safe height if needed, turn the
                                   wrist 180 deg clockwise (seen from the base), move straight up
                                   and down stroke_cm, `times` times, turn the wrist back the same
                                   way. The wrist servo measures one turn only, so this needs its
                                   calibration shifted half a turn (calib_roll_shift.py): the
                                   usual jaw angle then reads about +80 and clockwise has room.

Its own file: the agent only passes "shake" on to it.
"""
import numpy as np

from translator import Result

ACTIONS = {"shake": ["times", "stroke_cm"]}

SAFE_CM = 12.0       # the jaws at least this high above the surface before turning over
SPEED = 0.05         # m/s for the up-and-down strokes
MAX_TIMES, MAX_STROKE = 10, 4.0
DIRECTION = -1       # turn the wrist roll this way to turn the object over: -1 = clockwise seen
                     #   from the base (the other way the bottle is blocked)

PROMPT = (
    '- "shake" args {"times", "stroke_cm"}: holding something (e.g. a pepper bottle after\n'
    '  sidepick): turn it upside down (wrist 180 deg), move it up and down stroke_cm (1 to 4)\n'
    f'  `times` times (1 to {MAX_TIMES}), turn it back. Do it where the contents should land.\n')


def check(ag, act, args):
    if not ag.held:
        return "shake needs something held (pick it first)"
    try:
        n, s = int(args["times"]), float(args["stroke_cm"])
    except (TypeError, ValueError, KeyError):
        return 'shake needs "times" (a whole number) and "stroke_cm"'
    if not 1 <= n <= MAX_TIMES:
        return f"times must be 1 to {MAX_TIMES}"
    if not 1.0 <= s <= MAX_STROKE:
        return f"stroke_cm must be 1 to {MAX_STROKE:.0f}"
    return None


def _line(tr, dz):
    """Straight up (+) or down (-) dz metres keeping the gripper's direction and roll."""
    q, _ = tr.joints()
    p = tr.fk(q)[:3, 3]
    k, a = tr._axis(q)
    plan, why = tr._axis_line(q, p + np.array([0.0, 0.0, dz]), a, k)
    if plan is None:
        return f"cannot move straight {'up' if dz > 0 else 'down'} {abs(dz)*100:.1f} cm here ({why})"
    return tr._execute(np.array(plan), speed=SPEED, settle=False)


def do(ag, act, a):
    tr = ag.tr
    n, stroke = int(a["times"]), float(a["stroke_cm"]) / 100
    x, y, z = tr.where()["xyz"]
    f = tr.floor_z(x, y)
    h = z - (ag.table_z if f is None else f)
    note = ""
    if h < SAFE_CM / 100:                               # room to turn it over
        why = _line(tr, SAFE_CM / 100 - h)
        if why:
            return Result(False, f"not shaking: cannot lift to {SAFE_CM:.0f} cm first ({why})",
                          tr.where()["xyz"])
        note = f"lifted to {SAFE_CM:.0f} cm; "
    flip0 = getattr(tr, "roll_flip", 0.0)
    lo, hi = tr.roll_range()
    model_roll = tr.joints()[0][4]
    over = flip0 + DIRECTION * 180.0                 # clockwise seen from the base (see DIRECTION)
    if not lo <= tr.roll_servo(model_roll) + over <= hi:
        return Result(False, "not shaking: the wrist cannot turn the object over clockwise from this "
                      "jaw angle (its servo turns less than a full turn). Shift the wrist roll's "
                      "calibration half a turn first: python3 calib_roll_shift.py", tr.where()["xyz"])
    deg = over - flip0
    why = tr.set_roll_flip(over)
    if why:
        tr.set_roll_flip(flip0)                      # back to how it was
        return Result(False, f"not shaking: turning it over stopped ({why})", tr.where()["xyz"])
    done, why = 0, ""
    for _ in range(n):
        why = _line(tr, stroke) or _line(tr, -stroke)
        if why:
            break
        done += 1
    why_back = tr.set_roll_flip(flip0)               # turn it back upright (the same way back)
    held = tr.joints()[1] > ag.hold_limit()
    msg = (f"{note}turned over ({deg:+.0f} deg), shook {done} of {n} times ({stroke*100:.1f} cm), "
           f"turned back{'' if not why_back else ' only partly: ' + why_back}")
    if why:
        msg += f"; the shaking stopped: {why}"
    if not held:
        msg += "; the jaws seem to hold nothing now (it may have slipped out)"
    return Result(not why and not why_back and held, msg, tr.where()["xyz"])

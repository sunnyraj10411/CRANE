"""Open a door that hinges at its bottom edge (a toy oven), by its level handle bar. Its own
actions, kept apart from the picks:

    door_above {"angle_deg", "out_cm"}  go to the demo's view pose for a handle at about that
                                         spot, looking down at it, jaws open
    door_centre {}                       move level until the handle is on the demo's green box
    open_door {}                         the fixed motion:
        1. to ahead_cm in front of the handle, at its height, the gripper near level
        2. turn the wrist about 90 deg, so the jaws close from above and below
        3. ahead_cm straight ahead, close on the handle
        4. down and back along the arc the handle makes about the hinge, the gripper turning
           with the door, until the door is open_deg open
        5. hold it there hold_s seconds
        6. open the jaws, back off, turn the wrist back, look from the view pose

The handle's height is known (handle_cm above the surface, plus the grip_shift_cm found while
teaching), so its place in the picture taken from the view pose gives where it is on the table.
The whole motion is planned and checked against the recorded workspace before the arm moves.
The arm can only pull straight toward its base: the oven's front has to face the base.
Taught with:
    teach_demo.py --action opendoor --object oven --handle-cm 14.5 --hinge-cm 2.5
"""
import math
import time

import numpy as np

import actions_largepick as LP
from actions_shake import DIRECTION           # the way this robot's wrist is free to turn
from arm_geometry import arm_tilt, arm_tipped_axis, point
from translator import Result

ACTIONS = {"door_above": ["angle_deg", "out_cm"], "door_centre": [], "open_door": []}
LEVEL_TILTS = (90, 85, 80, 75, 70, 65, 60)   # going in: nearest level first (deg from straight down)
SHIFTS_CM = (0, 1, -1, 2, -2, 3, -3)         # door_above: the view moved in or out until reachable
MIN_OPEN = 50                                # a plan that opens the door less than this is refused

PROMPT = (
    '- "door_above" args {"angle_deg", "out_cm"}: opening a door only: go to the view pose for the\n'
    '  door\'s HANDLE at about that spot (your survey estimate), jaws open.\n'
    '- "door_centre" args {}: opening a door only: move level until the handle (cube_px: the whole\n'
    '  handle bar, as in the demo picture) is on the green box.\n'
    '- "open_door" args {}: opening a door only, once centred: the whole motion by itself: in front\n'
    '  of the handle, wrist turned, ahead, close, pull the door down and open, hold it, let go,\n'
    '  back off, look.\n')

DEMO_LINE = (
    '- opendoor_<object>: opens a door by its handle, with its own actions (never centre, approach\n'
    '  or grasp). Name the demo in every reply: "door_above" the HANDLE\'s survey angle and distance,\n'
    '  "door_centre" until it is centred, then "open_door". Judge from the picture afterwards whether\n'
    '  the door is open; if it is still closed, start again from "door_above".\n')

SURVEY = ("\n\nFor opening a door: list the door's HANDLE as the object with role \"pick\", with the "
          "handle's own position (not the oven's middle).")


def _dirs(x, y):
    r = math.hypot(x, y)
    return np.array([x / r, y / r, 0.0]), r


def surface_at(tr, table_z, x, y):
    f = tr.floor_z(x, y)
    return table_z if f is None else f


def view_plan(tr, table_z, d, x, y):
    """The view pose for a handle at (x, y): jaw tips view_back_cm nearer the base, view_cm above
    the surface in front of the oven, tilted view_tilt_deg. np.array."""
    out, _ = _dirs(x, y)
    V = np.array([x, y, 0.0]) - out * d["view_back_cm"] / 100
    V[2] = surface_at(tr, table_z, V[0], V[1]) + d["view_cm"] / 100
    return V


def view_pose(tr, table_z, d, x, y, shifts=SHIFTS_CM):
    """Go to the view pose. ('' , shift used in cm) or (why not, None)."""
    out, _ = _dirs(x, y)
    q0 = tr.joints()[0]
    why = "out of the arm's reach"
    for s in shifts:
        P = view_plan(tr, table_z, d, *(np.array([x, y, 0.0]) + out * s / 100)[:2])
        bad = tr.check_point(P)
        if bad:
            why = bad
            continue
        k, a = arm_tipped_axis(tr, P, d["view_tilt_deg"], q0)
        if tr.solve_axis_any(q0, P, a, k) is None:
            continue
        m = tr.move_to(*P)
        o = point(tr, d["view_tilt_deg"]) if m.ok else m
        if o.ok:
            return "", s
        why = o.reason
    return why, None


def handle_here(tr, d):
    """(x, y) of the handle when it is on the green box in the view pose."""
    p = np.array(tr.where()["xyz"])
    out, _ = _dirs(p[0], p[1])
    return (p + out * d["view_back_cm"] / 100)[:2]


def _step_to(tr, q, P, tilts):
    """From joints q: a checked move of the tips to P with the first tilt that works.
    (waypoints, joints, tilt, '') or (None, None, None, why)."""
    why = tr.check_point(P, pick=True)
    if why:
        return None, None, None, f"a point on the way is {why}"
    why = f"out of the arm's reach ({math.hypot(P[0], P[1]) * 100:.0f} cm out)"
    for t in tilts:
        k, a = arm_tipped_axis(tr, P, t, q)
        q2, err, ang = tr._solve_axis(q, P, a, k)
        if err > 0.003 or ang > 3.0:
            continue
        seg, bad = tr.joint_path(q, q2, pick=True)
        if seg is None:
            why = bad
            continue
        return seg, q2, t, ""
    return None, None, None, why


def pull_plan(tr, d, q, t0):
    """From the jaws closed on the handle (joints q, tilt t0): along the handle's arc about the
    hinge, straight toward the base. (waypoints, opened deg) or (None, reason)."""
    Q = tr.fk(q)[:3, 3].copy()
    out, _ = _dirs(Q[0], Q[1])
    R = (d["handle_cm"] - d["hinge_cm"]) / 100
    plan, qq, t, step, opened, why = [], np.asarray(q, float), t0, 5, 0, ""
    marks = []
    for ang in range(step, int(d["open_deg"]) + 1, step):
        th = math.radians(ang)
        P = Q - out * R * math.sin(th) - np.array([0, 0, R * (1 - math.cos(th))])
        want = t0 - ang                                  # the gripper turns with the door
        near = sorted((x for x in range(-10, 91, 5) if abs(x - t) <= 15), key=lambda x: abs(x - want))
        seg, q2, t2, why = _step_to(tr, qq, P, near)
        if seg is None:
            break
        plan += seg
        qq, t, opened = q2, t2, ang
        marks.append((len(plan), ang))
    if opened < min(MIN_OPEN, d["open_deg"]):
        return None, f"the door could only be pulled {opened} deg open: {why}"
    return plan, marks


def approach_plan(tr, table_z, d, hx, hy):
    """Before anything moves: the pose S ahead_cm in front of the handle, the tilt nearest level
    at which the arm can go straight in from there and then pull the door open.
    dict or (None, reason)."""
    q0 = tr.joints()[0]
    out, _ = _dirs(hx, hy)
    ahead = d["ahead_cm"] / 100
    S = np.array([hx, hy, 0.0]) - out * ahead
    S[2] = surface_at(tr, table_z, S[0], S[1]) + (d["handle_cm"] + d.get("grip_shift_cm", 0.0)) / 100
    E = S + out * ahead
    for P, what in ((S, "in front of the handle"), (E, "at the handle")):
        why = tr.check_point(P, pick=True)
        if why:
            return None, f"the spot {what} is {why}"
    why = "the arm cannot reach the handle with the gripper near level (too near the base or too far out)"
    for t in LEVEL_TILTS:
        k, a = arm_tipped_axis(tr, S, t, q0)
        qS = tr.solve_axis_any(q0, S, a, k)
        if qS is None:
            continue
        way, qE = straight_in(tr, qS, E, t)
        if way is None:
            continue
        pull, info = pull_plan(tr, d, qE, t)
        if pull is None:
            why = info
            continue
        return {"tilt": t, "S": S, "E": E, "qS": qS, "opened": info[-1][1]}, ""
    return None, why


def square_turn(tr, q):
    """The wrist turn (deg, about 90, the way this robot's wrist is free to turn) that makes the
    jaws close exactly up and down at the near-level pose q: the usual jaw angle is a few deg
    off square, and a bar gripped crooked would twist."""
    p = tr.fk(q)[:3, 3]
    out, _ = _dirs(p[0], p[1])
    side = np.array([-out[1], out[0], 0.0])
    k, _ = tr._axis(q)
    i = max((j for j in range(3) if j != k), key=lambda j: abs(float(tr.fk(q)[:3, j] @ side)))

    def off(turn):                                       # how much of the closing axis is sideways
        q2 = np.asarray(q, float).copy()
        q2[4] += turn
        return abs(float(tr.fk(q2)[:3, i] @ side))
    return float(min((DIRECTION * 90.0 + c for c in np.arange(-25, 25.1, 0.5)), key=off))


def straight_in(tr, q, E, t):
    """Level from the tips' place at q to E, the tilt kept (a few deg of change allowed).
    (waypoints, joints) or (None, reason)."""
    p = tr.fk(q)[:3, 3].copy()
    n = max(1, int(math.ceil(np.linalg.norm(E - p) / 0.01)))
    plan, qq = [], np.asarray(q, float)
    for i in range(1, n + 1):
        seg, qq, t, why = _step_to(tr, qq, p + (E - p) * i / n, (t, t - 3, t + 3, t - 6))
        if seg is None:
            return None, why
        plan += seg
    return plan, qq


def go_in_front(tr, plan, turn_deg):
    """From the view pose (or anywhere in front of the oven): to S near level, wrist turned.
    '' or why not."""
    if tr.joints()[1] < tr.s["gripper_open"] - 5:
        tr.set_gripper(tr.s["gripper_open"])
    q = tr.joints()[0]
    S = plan["S"]
    r_max = max(math.hypot(S[0], S[1]), math.hypot(*tr.fk(q)[:2, 3])) + 0.015
    way, why = tr.joint_path(q, plan["qS"], pick=True)
    if way is not None and any(math.hypot(*tr.fk(w)[:2, 3]) > r_max for w in way):
        way = None                                       # it would swing into the oven
    if way is not None:
        why = tr._execute(np.array(way), speed=0.03)
    else:
        m = tr.move_to(*S)
        o = point(tr, plan["tilt"]) if m.ok else m
        why = "" if o.ok else o.reason
    if why:
        return f"cannot get in front of the handle ({why})"
    why = tr.set_roll_flip(turn_deg)
    if why:
        tr.set_roll_flip(0.0)
        return f"cannot turn the wrist {turn_deg:+.0f} deg ({why})"
    return ""


def go_ahead(tr, plan):
    """Straight in to the handle. (note, why not)."""
    q = tr.joints()[0]
    way, why = straight_in(tr, q, plan["E"], arm_tilt(tr, q))
    if way is None:
        return "", why if isinstance(why, str) else "out of the arm's reach"
    why = tr._execute(np.array(way), speed=0.02)
    if why:
        left = float(np.linalg.norm(np.array(tr.where()["xyz"])[:2] - plan["E"][:2])) * 100
        if "possible collision" in why and left <= 3.0:  # pressed against the door: close here
            return f" (touched the door {left:.1f} cm early)", ""
        return "", why
    return "", ""


def back_off(tr, cm=6.0):
    """Jaws open: back out along the gripper, so both jaws clear the handle."""
    q = tr.joints()[0]
    p = tr.fk(q)[:3, 3].copy()
    k, a = tr._axis(q)
    for c in (cm, cm * 0.75, cm * 0.5):
        way, _ = tr._axis_line(q, p - a * c / 100, a, k)
        if way is not None:
            return tr._execute(np.array(way), speed=0.03)
    return "no way straight back out of the handle was found"


def open_motion(tr, table_z, d, hx, hy, hold_s=None, log=print):
    """The whole motion for a handle at (hx, hy). Result: ok = pulled as far as planned."""
    plan, why = approach_plan(tr, table_z, d, hx, hy)
    if plan is None:
        return Result(False, f"not started: {why}", tr.where()["xyz"])
    why = go_in_front(tr, plan, d["turn_deg"])
    if why:
        return Result(False, why, tr.where()["xyz"])
    note, why = go_ahead(tr, plan)
    if why:
        w2 = back_off(tr, d["ahead_cm"] * 0.75)
        if not w2:
            tr.set_roll_flip(0.0)
        return Result(False, f"stopped on the way to the handle: {why}", tr.where()["xyz"])
    g = LP.close_firm(tr)
    q = tr.joints()[0]
    pull, info = pull_plan(tr, d, q, arm_tilt(tr, q))
    if pull is None:                                     # planned before, so only if it ended up off
        why, opened = info, 0
    else:
        # no sag learning while the door holds the arm: it would push harder and harder
        why = tr._execute(np.array(pull), speed=0.03, learn=False, settle=False)
        opened = info[-1][1]
        if why:
            z0, z = tr.fk(q)[2, 3], tr.where()["xyz"][2]
            R = (d["handle_cm"] - d["hinge_cm"]) / 100
            opened = math.degrees(math.acos(max(-1.0, min(1.0, 1 - max(0.0, z0 - z) / R))))
    hold = d["hold_s"] if hold_s is None else hold_s
    if not why:
        log(f"        door pulled {opened:.0f} deg: holding it {hold:.0f} s ...")
        end = time.time() + (0 if tr.offline else hold)
        while time.time() < end:                         # the last command, so it neither pushes nor drops
            tr._send(tr.cmd_q, tr.grip_target())
            time.sleep(1 / tr.s["hz"])
    tr.set_gripper(tr.s["gripper_open"])
    off = back_off(tr)
    if not off:
        off = tr.set_roll_flip(0.0)
    tail = "" if not off else f"; backing off: {off}"
    if why:
        return Result(False, f"closed on the handle (gripper reading {g:.0f}){note}, but the pull stopped "
                      f"about {opened:.0f} deg open: {why}; let go{tail}", tr.where()["xyz"])
    return Result(True, f"closed at the handle (gripper reading {g:.0f}){note}, pulled down and back along "
                  f"a {opened:.0f} deg arc, held {hold:.0f} s, let go{tail}", tr.where()["xyz"])


class OpenDoor(LP.LargePick):
    """Lines the handle up the way the large pick lines up its object (measured test moves, the
    view kept); the rest is its own."""

    def demo(self):
        return self.ag.act_demo(("opendoor",))

    def outline(self):
        keep = getattr(self.ag, "cube_obb", None)        # the bar is level: its upright outline
        self.ag.cube_obb = None
        try:
            return super().outline()
        finally:
            self.ag.cube_obb = keep

    def check(self, act, args):
        ag, d = self.ag, self.demo()
        if ag.held:
            return "already holding something"
        if not d:
            return 'name the demo first ("demo": "opendoor_<object>")'
        if act == "door_above":
            return ""
        why = self.at_view()
        if why:
            return why.replace("large_above", "door_above")
        o, why = self.outline()
        if o is None:
            return why.replace("of the object", "of the handle bar")
        _, size, c, bc, _ = o                            # a thin bar: judged in the picture, not in
        dx, dy = c - bc                                  #   box heights
        tx, ty = ag.run_cfg.get("door_tol_x", 0.08), ag.run_cfg.get("door_tol_y", 0.04)
        centred = abs(dx) <= tx and abs(dy) <= ty
        if act == "door_centre":
            return "already centred on the box: open_door" if centred else ""
        if not centred:
            return (f"the handle's middle is {dx*100:+.0f}% of the picture's width and {dy*100:+.0f}% of its "
                    "height off the box (+ = right / low): door_centre")
        if ag.n_pick >= ag.run_cfg["max_pick_attempts"]:
            return "no attempts left; finish with done"
        return ""

    def do(self, act, a):
        ag, tr, d = self.ag, self.tr, self.demo()
        if act == "door_above":
            from agent import from_cyl
            self.reset()
            if tr.joints()[1] < tr.s["gripper_open"] - 5:
                tr.set_gripper(tr.s["gripper_open"])
            x, y, _ = from_cyl(a["angle_deg"], a["out_cm"], 0, ag.table_z)
            why, s = view_pose(tr, ag.table_z, d, x, y)
            if why:
                return Result(False, f"cannot get to the view pose for a handle at {a['angle_deg']:+.0f} deg, "
                              f"{a['out_cm']:.0f} cm out: {why}", tr.where()["xyz"])
            self.view_z = tr.where()["xyz"][2]
            return Result(True, "at the demo's view pose"
                          + (f" (moved {abs(s):.0f} cm {'further out' if s > 0 else 'nearer the base'} to be "
                             "reachable)" if s else "")
                          + ", jaws open: door_centre on the handle, then open_door", tr.where()["xyz"])
        if act == "door_centre":
            r = self.centre()
            r.reason = r.reason.replace("the large pick's reach", "the arm's reach for this view")
            return r
        hx, hy = handle_here(tr, d)
        r = open_motion(tr, ag.table_z, d, hx, hy)
        self.reset()
        if r.reason.startswith("not started"):
            return r
        ag.n_pick += 1
        ag.moved_objects = True
        why, _ = view_pose(tr, ag.table_z, d, hx, hy)    # look at the result
        r.reason += ("; the picture is taken from the view pose again: is the door open?" if not why else
                     "; could not go back to the view pose (use look)")
        r.position = tr.where()["xyz"]
        return r

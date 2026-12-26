"""Side pick: a tall object (a bottle) taken from the side, lined up FROM ABOVE so the arm is
stretched out with the gripper near level only for the last few seconds. Its own actions,
kept apart from the normal pick:

    side_above  {"angle_deg", "out_cm"}  go above that spot at the demo's height, gripper
                                          pointing as in the demo picture (as near straight
                                          down as the arm can there), jaws open
    side_centre {}                        move level (height and direction kept) until the
                                          object is centred on the demo's green box, both ways
                                          (measured test moves first)
    side_place  {"angle_deg", "out_cm"}  holding it: carry it upright to that spot at the
                                          same height and direction, down until its bottom is
                                          just above the surface, open slowly, back out, up
    sidepick    {}                        the demo's fixed motion from the above pose: back
                                          toward the base by the demo's distance (still high),
                                          down to the demo's grip height there, turn the
                                          gripper near level, straight in (level), close
                                          slowly, lift

Taught with: teach_demo.py --action sidepick --object NAME (the picture is taken from above).
"""
import math
import time

import numpy as np

from translator import Result
from arm_geometry import arm_tipped_axis, arm_tilt, point   # noqa: F401

SQUEEZE = 15.0      # side pick: after the jaws meet the object, command them this far past it
                    #   (a normal pick uses the translator's squeeze, 8); more = a firmer grip
CLOSE_STEP = 0.75   # the jaws close this much per tick (slow, so a round object is clamped,
                    #   not pushed out sideways); normal closing is the translator's gripper_step
TILTS = range(90, 50, -5)   # the near-level tilts tried for the way in (deg from straight down)
FLIP = False        # True: grip with the jaws turned half a turn about their own axis first.
                    #   Off: turning the empty jaws anticlockwise is blocked on this arm (the
                    #   gripper cable, about 75 deg round); "shake" needs the wrist roll's
                    #   calibration shifted half a turn instead (calib_roll_shift.py)

ACTIONS = {"side_above": ["angle_deg", "out_cm"], "side_centre": [], "sidepick": [],
           "side_place": ["angle_deg", "out_cm"]}
PLACE_GAP_CM = 0.3   # side_place lets go with the object's bottom this far above the surface

PROMPT = (
    '- "side_above" args {"angle_deg", "out_cm"}: side pick only: go above that spot (from the\n'
    '  survey) at the side pick demo\'s height, gripper pointing down as in the demo, jaws open.\n'
    '- "side_centre" args {}: side pick only: move level (height kept) until the object\n'
    '  (cube_px) is centred on its green box, left-right AND up-down in the picture.\n'
    '- "sidepick" args {}: side pick only, once centred and about the box\'s size: the demo\'s\n'
    '  motion: back off, down to the grip height, turn the gripper near level, straight in,\n'
    '  close, lift.\n'
    '- "side_place" args {"angle_deg", "out_cm"}: holding an object taken with sidepick: carry it\n'
    '  upright at its height to that spot (pick a clear spot to the side, about as far out as\n'
    '  where it was picked), set it down standing, open slowly, back out, up.\n')

DEMO_LINE = (
    '- sidepick_<object>: a tall object taken FROM THE SIDE, lined up FROM ABOVE, with its own\n'
    '  actions (never centre, approach or grasp). Name the demo, "side_above" the object\'s\n'
    '  survey angle and distance, "side_centre" until it is centred on the box and 0.8 to 1.25x\n'
    '  its width, then "sidepick".\n')


def flip_deg(tr):
    """How far to turn the jaws for gripping: half a turn, the way the wrist servo's range
    allows (0 if FLIP is off)."""
    if not FLIP:
        return 0.0
    lo, hi = tr.roll_range()
    home = tr.roll_home
    return 180.0 if home + 180.0 <= hi else -180.0


def unflip(tr):
    """The jaws back to their usual angle (camera on top). '' or why not."""
    return tr.set_roll_flip(0.0)


def side_motion(tr, table_z, d, log=print):
    """The side pick's fixed motion from the above pose (jaw tips over the object), with the
    demo's settings d: height_cm (grip height above the surface), distance_cm (the level
    in-move), lift_cm. 1) back toward the base by distance_cm, still high and pointing as
    in the picture; 2) straight down to the grip height there (distance_cm back from the
    object, so nothing is hit); 3) turn the gripper near level about the jaw tips (the
    wrist swings back, away from the object); 4) straight in, level, close slowly, lift.
    Everything is planned and checked before the arm moves. Result (ok = holding)."""
    q0, _ = tr.joints()
    p0 = tr.fk(q0)[:3, 3].copy()
    dist = d.get("distance_cm", 5.0) / 100
    f = tr.floor_z(p0[0], p0[1])
    E = np.array([p0[0], p0[1], (table_z if f is None else f) + d.get("height_cm", 6.0) / 100])
    r = np.array([E[0], E[1], 0.0])
    if np.linalg.norm(r) < 1e-6:
        return Result(False, "the object is at the base", p0.tolist())
    r /= np.linalg.norm(r)
    S = E - r * dist                       # where the level in-move starts
    B = np.array([S[0], S[1], p0[2]])      # above S, at the picture's height
    if B[2] < S[2] + 0.01:
        return Result(False, "the above pose is not above the grip height", p0.tolist())
    def move_plan(q_from, P):
        """A straight line to P keeping the direction; else a checked joint move to P at the
        same tilt (the direction turns a little with the position). (plan, q_end, why)."""
        k_, a_ = tr._axis(q_from)
        plan, q_end = tr._axis_line(q_from, P, a_, k_)
        if plan is not None:
            return plan, q_end, ""
        for dt in (0, 5, 10, -5):
            k_, a_ = arm_tipped_axis(tr, P, arm_tilt(tr, q_from) + dt, q_from)
            q_end = tr.solve_axis_any(q_from, P, a_, k_)
            if q_end is None:
                continue
            plan, why = tr.joint_path(q_from, q_end, pick=True)
            if plan is not None:
                return plan, q_end, ""
        return None, None, "out of the arm's reach with about that direction"
    back, qB, why = move_plan(q0, B)
    if back is None:
        return Result(False, f"cannot move back toward the base ({why})", p0.tolist())
    result = _plan_rest(tr, move_plan, qB, S, E, d, dist, p0)
    if isinstance(result, Result):
        return result
    t, qT, aT, kT = result
    if tr.joints()[1] < tr.s["gripper_open"] - 5:
        tr.set_gripper(tr.s["gripper_open"])
    why = tr._execute(np.array(back), speed=0.03)              # 1) back
    if why:
        return Result(False, f"moving back: {why}", tr.where()["xyz"])
    why = tr.set_roll_flip(flip_deg(tr))                       #    jaws half a turn, for "shake"
    if why:
        unflip(tr)
        return Result(False, f"turning the jaws for the grip: {why}", tr.where()["xyz"])
    down, _, why = move_plan(tr.joints()[0], S)               # 2) down (re-planned from here)
    if down is None:
        return Result(False, f"cannot go down to the grip height ({why})", tr.where()["xyz"])
    why = tr._execute(np.array(down), speed=0.02, settle=False)
    if why:
        return Result(False, f"going down: {why}", tr.where()["xyz"])
    q = tr.joints()[0]                                         # 3) turn near level about the tips
    plan, why = tr._turn_to(q, aT, kT, q_end=qT)
    if plan is None:
        plan, why = tr.joint_path(q, qT, pick=True)
    if plan is None:
        return Result(False, f"turning the gripper to {t} deg: {why}", tr.where()["xyz"])
    why = tr._execute(np.array(plan), speed=0.02)
    if why:
        return Result(False, f"turning the gripper to {t} deg: {why}", tr.where()["xyz"])
    res = side_grasp(tr, dist, d.get("lift_cm", 4.0) / 100)   # 4) in (level), close, lift
    flipped = ", jaws turned half a turn" if abs(getattr(tr, "roll_flip", 0.0)) > 1 else ""
    return Result(res.ok, f"gripper {t} deg from straight down{flipped}; " + res.reason,
                  res.position)


def _plan_rest(tr, move_plan, qB, S, E, d, dist, p0):
    """Plan down, the near-level turn and the way in from qB. (tilt, joints at S) or Result."""
    down, qS, why = move_plan(qB, S)
    if down is None:
        return Result(False, f"cannot go down to the grip height ({why})", p0.tolist())
    want = d.get("tilt_deg")
    tilts = ([int(round(want))] if want else []) + [t for t in TILTS if not want or t != int(round(want))]
    last, choice = "no near-level direction (90 to 55 deg) works there", None
    for t in tilts:
        k, a = arm_tipped_axis(tr, S, t, qS)
        qT = tr.solve_axis_any(qS, S, a, k)
        if qT is None:
            last = f"cannot point {t} deg from straight down at the grip height"
            continue
        inn, why = tr._axis_line(qT, E, a, k)
        if inn is None:
            last = f"cannot go straight in at {t} deg ({why})"
            continue
        choice = (t, qT, a, k)
        break
    if choice is None:
        out = math.hypot(E[0], E[1]) * 100
        return Result(False, f"the side motion is not possible here ({last}); the object is {out:.0f} cm "
                      f"out, and a near-level gripper needs about 23 cm + the demo's {dist*100:.0f} cm "
                      "in-move", p0.tolist())
    return choice


class SidePick:
    def __init__(self, ag):
        self.ag = ag
        self.reset()

    def reset(self):
        self.last = None        # (picture centre, world move (across, out) in cm) of the last move
        self.samples = []       # [(move (across, out) cm, picture shift (x, y))]
        self.above_z = None     # the height side_above set (side_centre keeps it)

    @property
    def tr(self):
        return self.ag.tr

    def demo(self):
        return self.ag.act_demo(("sidepick",))

    def outline(self):
        """((dx, dy) off the box in box widths/heights, width ratio, centre (x, y)), or
        (None, reason)."""
        px = getattr(self.ag, "cube_px", None)
        if px is None:
            return None, 'needs "cube_px" in the same reply: your outline of the object in the picture'
        try:
            x0, y0, x1, y1 = (float(v) for v in px)
        except (TypeError, ValueError):
            return None, "cube_px must be [x0, y0, x1, y1] (fractions of the picture)"
        b = self.demo()["box"]
        bw, bh = b[2] - b[0], b[3] - b[1]
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        bc = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
        return (((c[0] - bc[0]) / bw, (c[1] - bc[1]) / bh), (x1 - x0) / bw, c, bc), ""

    def at_above(self):
        """'' if the gripper points straight down at the demo's height, else why not."""
        tr, d = self.tr, self.demo()
        z = tr.where()["xyz"][2]
        if getattr(self, "above_z", None) is None:
            return "side_above first"
        want = getattr(self, "above_tilt", d.get("above_tilt_deg", 0.0))   # as side_above set it
        if abs(arm_tilt(tr) - want) > 12:          # centring may add up to 10 deg
            return (f"the gripper is {arm_tilt(tr):.0f} deg from straight down, not the demo's "
                    f"{want:.0f}: side_above first")
        if abs(z - self.above_z) > 0.02:
            return (f"the jaws are {abs(z - self.above_z)*100:.0f} cm off the side_above height: "
                    "side_above first")
        return ""

    # ------------------------------------------------------------------ checks
    def check(self, act, args):
        ag, d = self.ag, self.demo()
        if act == "side_place":
            if not ag.held:
                return "side_place needs the object held (sidepick it first)"
            if not d:
                return 'name the side pick demo it was taken with ("demo": "sidepick_<object>")'
            return None
        if ag.held:
            return "already holding something"
        if not d:
            return 'name the side pick demo first ("demo": "sidepick_<object>")'
        if "above_cm" not in d:
            return (f"the side pick demo was taught the old way (from the side); teach it again: "
                    f"python3 teach_demo.py --action sidepick --object {d.get('object', 'NAME')}")
        if act == "side_above":
            return None
        why = self.at_above()
        if why:
            return why
        o, why = self.outline()
        if o is None:
            return why
        (dx, dy), wr, _, _ = o
        tol = ag.run_cfg.get("sidepick_center_tol", 0.1)
        if act == "side_centre":
            if abs(dx) <= tol and abs(dy) <= tol:
                return (f"already centred on the box (within {tol*100:.0f}%): sidepick if it is "
                        "about the box's width")
            return None
        if act == "sidepick":
            if not ag.jaws_open():
                return "open the jaws first (side_above opens them)"
            smin = ag.run_cfg.get("sidepick_size_min", 0.9)
            smax = ag.run_cfg.get("sidepick_size_max", 1.1)
            why = []
            if abs(dx) > tol or abs(dy) > tol:
                why.append(f"it is {dx*100:+.0f}% / {dy*100:+.0f}% of the box off (left-right / "
                           "up-down): side_centre")
            if not smin <= wr <= smax:
                why.append(f"it is {wr:.2f}x the box's width (the demo's object looks "
                           f"{smin} to {smax}x): is it the right object?")
            if why:
                return "not side picking yet: " + "; ".join(why)
            if ag.n_pick >= ag.run_cfg["max_pick_attempts"]:
                return "no grasp attempts left; finish with done"
            from agent import MARK_KINDS
            unmarked = [k for k in MARK_KINDS if ag.uses(k) and not getattr(ag, k + "_spot", None)]
            if unmarked and not args.get("no_mark"):
                return ("mark the " + " and ".join(unmarked) + " spot first (a held object hides the "
                        "picture); or sidepick with args {\"no_mark\": true} if this job needs none")
        return None

    # ------------------------------------------------------------------ actions
    def do(self, act, a):
        if act == "side_above":
            return self.above(a["angle_deg"], a["out_cm"])
        if act == "side_centre":
            return self.centre()
        if act == "sidepick":
            return self.grasp()
        if act == "side_place":
            return self.place(a["angle_deg"], a["out_cm"])
        return Result(False, f"unknown side pick action {act}", self.tr.where()["xyz"])

    def place(self, angle_deg, out_cm):
        """Carry the held object (taken from the side) upright to (angle, out) at the same
        height and gripper direction, go straight down until its bottom is PLACE_GAP_CM above
        the surface (the jaws at the demo's grip height + that), open slowly, back out level
        by the demo's distance, go up."""
        from agent import from_cyl
        tr, ag, d = self.tr, self.ag, self.demo()
        q, _ = tr.joints()
        p = tr.fk(q)[:3, 3].copy()
        t = arm_tilt(tr)
        x, y, _ = from_cyl(angle_deg, out_cm, 0, ag.table_z)
        f = tr.floor_z(x, y)
        if f is None:
            return Result(False, f"{angle_deg:+.0f} deg, {out_cm:.0f} cm out is not in the recorded "
                          "workspace", p.tolist())
        z_rel = f + (d.get("height_cm", 6.0) + PLACE_GAP_CM) / 100
        P = np.array([x, y, max(p[2], z_rel + 0.02)])        # carry at the current height (or higher)
        # 1) carry: one checked joint move to above the spot, same tilt (the object stays upright)
        k, a = arm_tipped_axis(tr, P, t, q)
        q1 = tr.solve_axis_any(q, P, a, k)
        if q1 is None:
            return Result(False, f"cannot hold it at {t:.0f} deg from straight down there (out of the "
                          "arm's reach that way); try a spot about as far out as where it was picked",
                          p.tolist())
        plan, why = tr.joint_path(q, q1, pick=True)
        if plan is None:
            return Result(False, f"cannot carry it there ({why})", p.tolist())
        why = tr._execute(np.array(plan), speed=0.03)
        if why:
            return Result(False, f"carrying: {why}", tr.where()["xyz"])
        # 2) straight down until the bottom is just above the surface
        q = tr.joints()[0]
        k, a = tr._axis(q)
        P2 = tr.fk(q)[:3, 3].copy()
        P2[2] = z_rel
        plan, why = tr._axis_line(q, P2, a, k)
        if plan is None:
            return Result(False, f"cannot set it down here ({why}); still holding it", tr.where()["xyz"])
        why = tr._execute(np.array(plan), speed=0.015, settle=False)
        if why and "possible collision" not in why:
            return Result(False, f"setting it down: {why}; still holding it", tr.where()["xyz"])
        note = f" (stopped a little high: {why})" if why else ""
        # 3) open slowly, back out level, go up
        tr.set_gripper(tr.s["gripper_open"], seconds=abs(tr.s["gripper_open"] - tr.joints()[1])
                       / CLOSE_STEP / tr.s["hz"] + 1.0, step=CLOSE_STEP)
        q = tr.joints()[0]
        k, a = tr._axis(q)
        p3 = tr.fk(q)[:3, 3]
        h = np.array([a[0], a[1], 0.0])
        if np.linalg.norm(h) > 1e-6:
            h /= np.linalg.norm(h)
            plan, _ = tr._axis_line(q, p3 - h * d.get("distance_cm", 5.0) / 100, a, k)
            if plan is not None:
                tr._execute(np.array(plan), speed=0.015, settle=False)
        q = tr.joints()[0]
        k, a = tr._axis(q)
        plan, _ = tr._axis_line(q, tr.fk(q)[:3, 3] + np.array([0.0, 0.0, 0.05]), a, k)
        if plan is not None:
            tr._execute(np.array(plan), speed=0.02)
        self.reset()
        why = unflip(tr)                         # jaws empty: back to the usual angle
        if why:
            note += f"; the jaws could not turn back to their usual angle ({why})"
        return Result(True, f"set it down standing at {angle_deg:+.0f} deg, {out_cm:.0f} cm out, opened, "
                      f"backed out{note}", tr.where()["xyz"])

    def above(self, angle_deg, out_cm):
        from agent import from_cyl
        tr, ag, d = self.tr, self.ag, self.demo()
        self.reset()
        x, y, _ = from_cyl(angle_deg, out_cm, 0, ag.table_z)
        f = tr.floor_z(x, y)
        if f is None:
            return Result(False, f"{angle_deg:+.0f} deg, {out_cm:.0f} cm out is not in the recorded "
                          "workspace", tr.where()["xyz"])
        if tr.joints()[1] < tr.s["gripper_open"] - 5:
            tr.set_gripper(tr.s["gripper_open"])
        why = unflip(tr)                         # the camera back on top for the pictures
        if why:
            return Result(False, f"cannot turn the jaws back to their usual angle ({why})",
                          tr.where()["xyz"])
        z = f + d["above_cm"] / 100
        self.above_z = None
        r = tr.move_to(x, y, z)
        if not r.ok:
            return Result(False, f"cannot go above that spot: {r.reason}", tr.where()["xyz"])
        want = d.get("above_tilt_deg", 0.0)      # the demo picture's direction (as near down as works)
        o, used = None, want
        for t in (want, want + 5, want - 5, want + 10, want - 10):   # nearest that works here
            if t < 0:
                continue
            o, used = point(tr, t), t
            if o.ok:
                break
        if not o.ok:
            return Result(False, f"above the spot but cannot point within 10 deg of the demo's "
                          f"{want:.0f} deg from straight down here: {o.reason}; try a spot a little "
                          "closer or further out", tr.where()["xyz"])
        self.above_z = tr.where()["xyz"][2]          # side_centre keeps this height
        self.above_tilt = used
        note = "" if used == want else f" (the demo's {want:.0f} deg is not reachable here)"
        return Result(True, f"above {angle_deg:+.0f} deg, {out_cm:.0f} cm out{note}, jaws "
                      f"{d['above_cm']:.0f} cm above the surface, {arm_tilt(tr):.0f} deg from "
                      "straight down, open: side_centre onto the object, then sidepick",
                      tr.where()["xyz"])

    def _dirs(self):
        x, y, _ = self.tr.where()["xyz"]
        ang = math.atan2(y, x)
        return (np.array([-math.sin(ang), math.cos(ang), 0.0]),     # across (+ = counterclockwise)
                np.array([math.cos(ang), math.sin(ang), 0.0]))      # out (+ = away from the base)

    def _level_move(self, across_cm, out_cm):
        """Move the jaw tips level (height kept) by (across, out) cm, the gripper pointing as
        in the demo picture (its tilt; up to 10 deg more if the arm cannot reach otherwise).
        '' or why not."""
        tr = self.tr
        q, _ = tr.joints()
        p = tr.fk(q)[:3, 3]
        ac, ou = self._dirs()
        p1 = p + (ac * across_cm + ou * out_cm) / 100
        want = getattr(self, "above_tilt", self.demo().get("above_tilt_deg", 0.0))
        last = "out of the arm's reach there"
        for t in (want, want + 5, want + 10):
            k, a = arm_tipped_axis(tr, p1, t, q)
            q1 = tr.solve_axis_any(q, p1, a, k)
            if q1 is None:
                continue
            plan, why = tr.joint_path(q, q1, pick=True)
            if plan is None:
                last = why
                continue
            return tr._execute(np.array(plan), speed=0.02)
        return last

    def centre(self):
        """Move level so the outline's centre comes onto the box's: test moves (across, then
        out) to measure how the picture shifts, then measured moves."""
        ag = self.ag
        o, _ = self.outline()
        _, _, c, bc = o
        if self.last is not None:
            c0, mv = self.last
            self.samples.append((np.array(mv, float), c - c0))
        self.last = None
        M = np.array([m for m, _ in self.samples]) if self.samples else np.zeros((0, 2))
        if len(self.samples) < 2 or abs(np.linalg.det(M.T @ M)) < 1e-6:
            mv = (0.7, 0.0) if not any(abs(m[0]) > 1e-6 for m, _ in self.samples) else (0.0, 0.7)
            how = (f"a test move ({'across' if mv[0] else 'out'} +0.7 cm) to measure how the "
                   "picture shifts")
        else:
            S = np.array([s for _, s in self.samples])
            J, *_ = np.linalg.lstsq(M, S, rcond=None)          # picture shift = move @ J
            want = bc - c
            try:
                mv = np.linalg.solve(J.T, want) * ag.run_cfg.get("centre_gain", 0.7)
            except np.linalg.LinAlgError:
                mv = np.array([0.7, 0.0])
            lim = min(ag.run_cfg.get("centre_max_cm", 2.0), ag.run_cfg.get("fine_move_cm", 2.0))
            mv = np.clip(mv, -lim, lim)
            how = "measured"
        why = self._level_move(mv[0], mv[1])
        if why:
            return Result(False, f"cannot move there: {why}", self.tr.where()["xyz"])
        self.last = (c, tuple(float(v) for v in mv))
        return Result(True, f"moved across {mv[0]:+.1f} cm, out {mv[1]:+.1f} cm ({how}; height kept, "
                      f"{arm_tilt(self.tr):.0f} deg from straight down)", self.tr.where()["xyz"])

    def grasp(self):
        ag = self.ag
        res = side_motion(self.tr, ag.table_z, self.demo())
        if res.ok or "closed on nothing" in res.reason or "slipped" in res.reason:
            ag.n_pick += 1
        self.reset()
        return res


# ---------------------------------------------------------------------- the grasp itself
def side_grasp(tr, dist, lift=0.04):
    """Grasp from the side (a tall object such as a bottle): open, go dist metres straight
    in, level (the jaws keep their height and the gripper its direction), close slowly, lift straight up lift metres
    keeping the direction, check the object is held. No floor stop: the forward distance
    is the demo's."""
    q, g_now = tr.joints()
    if g_now < tr.s["gripper_open"] - 5:
        tr.set_gripper(tr.s["gripper_open"])
    q, _ = tr.joints()
    p = tr.fk(q)[:3, 3].copy()
    k, a = tr._axis(q)
    note = ""
    # go in LEVEL (the jaws keep their height, the gripper keeps its direction): along a
    # tilted gripper the jaws would sink and the wrist come down onto a tall object
    h = np.array([a[0], a[1], 0.0])
    if np.linalg.norm(h) < 1e-6:
        return Result(False, "the gripper points straight down: no level way in; not closing",
                      p.tolist())
    h /= np.linalg.norm(h)
    plan, _ = tr._axis_line(q, p + h * dist, a, k)
    if plan is None:
        d = 0.0
        for s_ in np.arange(0.005, dist + 1e-9, 0.005):
            if tr._axis_line(q, p + h * s_, a, k)[0] is None:
                break
            d = s_
        if d < 0.005:
            return Result(False, "cannot move straight in (level) here (the arm is at the "
                                 "end of its range that way); not closing", p.tolist())
        plan, _ = tr._axis_line(q, p + h * d, a, k)
        note = f" (could only go {d*100:.1f} of {dist*100:.1f} cm in)"
    why = tr._execute(np.array(plan), speed=0.015, learn_deg=2.0, settle=False)
    if why and "possible collision" in why:
        # stopped on the load on the way in (often just the arm stretching out): close where
        # it is anyway; the lift shows whether the object is held
        note += f" (the way in stopped early: {why}; closed where it was)"
    elif why:
        return Result(False, why + " (not closing)", tr.where()["xyz"])
    st = CLOSE_STEP           # close slowly (a round object slides out otherwise)
    span = abs(tr.joints()[1] - tr.s["gripper_closed"])
    g = tr.set_gripper(tr.s["gripper_closed"], seconds=span / st / tr.s["hz"] + 1.0, step=st)
    held = g > tr.s["gripper_closed"] + tr.s["hold_threshold"]
    if held:
        # squeeze harder than a normal pick (a heavy, smooth bottle): command the jaws this far
        # past where they met it; LeRobot never lets a command lead the reading by more than
        # max_relative_target, so more than that adds nothing
        sq = min(SQUEEZE, float(tr.s.get("max_relative_target", SQUEEZE)))
        tr._send(tr.cmd_q, max(tr.s["gripper_closed"], g - sq))
        time.sleep(0.3)                                  # let it tighten before lifting
    q2 = tr.joints()[0]
    p2 = tr.fk(q2)[:3, 3]
    plan, _ = tr._axis_line(q2, p2 + np.array([0.0, 0.0, lift]), a, k)
    if plan is not None:
        tr._execute(np.array(plan), speed=0.02)
    else:
        tr.move_to(p2[0], p2[1], p2[2] + lift)
    g_after = tr.joints()[1]
    if held and g_after <= tr.s["gripper_closed"] + tr.s["hold_threshold"]:
        return Result(False, f"gripped it (gripper at {g:.0f}) but it slipped out while lifting "
                             f"(gripper now {g_after:.0f})", tr.where()["xyz"])
    msg = f"{'holding the object' if held else 'gripper closed on nothing'} (gripper at {g:.0f}){note}"
    return Result(held, msg, tr.where()["xyz"])

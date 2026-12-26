"""Large pick: a large object (a loaf of bread) that runs off the picture up close. It is lined
up from a VIEW POSE high up (the demo's view height, e.g. 17 cm), the gripper tilted toward it
so the camera sees all of it, then picked with a fixed maneuver. Its own actions, kept apart
from the normal pick:

    large_above {"angle_deg", "out_cm"}  go to the view pose for a grip point at that spot (the
                                          object's position from the survey), jaws open
    large_centre {}                       move level (height and tilt kept) until the object is
                                          centred on the demo's green box (test moves first)
    largepick {}                          the maneuver: to above the grip point, the gripper at
                                          the tilt nearest straight down that reaches it (tilted
                                          when far out); straight down to the grip height with
                                          that tilt; close slowly and firmly; straight back up

The view pose's jaw tips sit view_back_cm closer to the base than the grip point (where the
jaws close, grip_cm above the recorded surface), view_cm up, tilted view_tilt_deg toward it.
The view pose is always the demo's exactly, so the green box means the object is at the grip
point. The survey position is only an estimate: large_above moves the view in or out along the
line from the base until the demo's view pose is reachable, and large_centre fits the object.
Taught with:
    teach_demo.py --action largepick --object bread --view-cm 17 --view-tilt 30 --view-back 4 --grip-cm 1
"""
import math
import time

import numpy as np

from translator import Result
from arm_geometry import arm_tipped_axis, arm_tilt, point

ACTIONS = {"large_above": ["angle_deg", "out_cm"], "large_centre": [], "largepick": []}
CLOSE_STEP = 0.75   # the jaws close this much per tick (slowly)
SQUEEZE = 15.0      # after the jaws meet the object, command them this far past it (firm)
SHIFTS_CM = (0, 2, -2, 4, -4, 6, -6, 8, -8)   # large_above: the view moved this far out (+) or in
                                            #   (-) from the estimate until reachable
GRIP_TILTS = (0, 10, 20, 30, 40, 50, 60, 70)  # largepick: tilts tried, nearest straight down first

PROMPT = (
    '- "large_above" args {"angle_deg", "out_cm"}: large pick only: go to the view pose for\n'
    '  the object at about that spot (your survey estimate; the view may be placed a little in or\n'
    '  out to be reachable): high up, the gripper tilted toward it, jaws open.\n'
    '- "large_centre" args {}: large pick only: move level (height kept) until the object\n'
    '  (cube_px) is centred on its green box, left-right AND up-down in the picture. With a\n'
    '  large pick, also give "cube_obb": [cx, cy, length, width, angle_deg]: the object\'s centre,\n'
    '  its length and width along its OWN sides (fractions of the picture) and how far its long\n'
    '  side is turned from the picture\'s horizontal (deg, + = clockwise): a turned object\'s\n'
    '  upright outline is larger than the object.\n'
    '- "largepick" args {}: large pick only, once centred and about the box\'s size: the\n'
    '  demo\'s maneuver: over the object, straight down, close firmly, straight back up.\n')

DEMO_LINE = (
    '- largepick_<object>: a LARGE object lined up from high up, with its own actions (never\n'
    '  centre, approach or grasp). Name the demo, "large_above" the object\'s survey angle and\n'
    '  distance, "large_centre" until it is centred on the box and about its size, then\n'
    '  "largepick".\n')


def grip_point(tr, table_z, d, q=None):
    """The grip point for the view pose q: view_back_cm further out (level, away from the
    base) than the jaw tips, at grip_cm above the recorded surface there. np.array."""
    q = tr.joints()[0] if q is None else q
    p = tr.fk(q)[:3, 3]
    r = math.hypot(p[0], p[1])
    b = d.get("view_back_cm", 4.0) / 100
    x, y = p[0] * (r + b) / r, p[1] * (r + b) / r
    f = tr.floor_z(x, y)
    return np.array([x, y, (table_z if f is None else f) + d["grip_cm"] / 100])


def view_pose(tr, table_z, d, x, y, used=None, shifts=SHIFTS_CM):
    """Go to the demo's view pose (exactly: jaw tips view_back_cm closer to the base than the
    grip point, view_cm above the surface there, tilted view_tilt_deg) for a grip point at
    (x, y), taken as an estimate: if the arm cannot reach it there, the grip point is moved
    out or in along the line from the base by `shifts` (cm) until it can. Planned before
    anything moves. '' or why not; `used` (a dict) gets the shift_cm used."""
    r = math.hypot(x, y)
    back, h, t = d.get("view_back_cm", 4.0) / 100, d["view_cm"] / 100, d["view_tilt_deg"]
    q0 = tr.joints()[0]
    for s in shifts:
        r2 = r + s / 100
        rv = r2 - back
        if rv < 0.1:
            continue
        gx, gy = x * r2 / r, y * r2 / r
        f = tr.floor_z(gx, gy)
        if f is None:
            continue
        P = np.array([gx * rv / r2, gy * rv / r2, f + h])
        if tr.check_point(P):
            continue
        k, a = arm_tipped_axis(tr, P, t, q0)
        if tr.solve_axis_any(q0, P, a, k) is None:
            continue
        m = tr.move_to(*P)                               # found one: go there and tilt
        if not m.ok:
            continue
        o = point(tr, t)
        if not o.ok:
            continue
        if used is not None:
            used["shift_cm"] = float(s)
        return ""
    lo, hi = min(shifts), max(shifts)
    return (f"the demo's view pose is out of reach for this spot, moved {lo:+.0f} to {hi:+.0f} cm "
            "along the line from the base; the object may be too near the base or too far out for "
            "the large pick")


def close_firm(tr):
    """Close slowly, then squeeze firmly. The gripper reading where the jaws stopped."""
    span = abs(tr.joints()[1] - tr.s["gripper_closed"])
    g = tr.set_gripper(tr.s["gripper_closed"], seconds=span / CLOSE_STEP / tr.s["hz"] + 1.0,
                       step=CLOSE_STEP)
    if g > tr.s["gripper_closed"] + tr.s["hold_threshold"]:
        sq = min(SQUEEZE, float(tr.s.get("max_relative_target", SQUEEZE)))
        tr._send(tr.cmd_q, max(tr.s["gripper_closed"], g - sq))
        time.sleep(0.3)
    return g


def maneuver(tr, table_z, d):
    """From the view pose: the grip point is view_back_cm beyond the jaw tips. Choose the tilt
    nearest straight down at which the jaw tips reach the grip point and can go straight up
    from it (tilted is fine when far out), and how high that vertical line can start (the view
    height, else lower). Go to its top with that tilt, straight down, close firmly, straight
    back up. Result (ok = holding)."""
    q0, _ = tr.joints()
    p0 = tr.fk(q0)[:3, 3].copy()
    G = grip_point(tr, table_z, d, q0)
    if tr.joints()[1] < tr.s["gripper_open"] - 5:
        tr.set_gripper(tr.s["gripper_open"])
    tops = [z for z in (p0[2], p0[2] - 0.03, p0[2] - 0.06, p0[2] - 0.09) if z > G[2] + 0.04]
    found = None                                         # 1) plan: tilt and the line's top
    for t in GRIP_TILTS:
        k, a = arm_tipped_axis(tr, G, t, q0)
        qG = tr.solve_axis_any(q0, G, a, k)
        if qG is None:
            continue
        for z in tops:
            T = np.array([G[0], G[1], z])
            if tr.check_point(T):
                continue
            up, _ = tr._axis_line(qG, T, a, k)
            if up is not None:
                found = (t, T, up, qG)
                break
        if found:
            break
    if found is None:
        return Result(False, f"cannot reach the grip point here going straight down with any tilt up to "
                      f"{GRIP_TILTS[-1]} deg (the object is out of the arm's reach for this pick)",
                      tr.where()["xyz"])
    t_use, T, up, qG = found
    m = tr.move_to(*T)                                   # 2) to the top of the line, tilted
    if not m.ok:
        return Result(False, f"cannot move over the object ({m.reason})", tr.where()["xyz"])
    o = point(tr, t_use)
    if not o.ok:
        return Result(False, f"cannot tilt the gripper to {t_use} deg over the object ({o.reason})",
                      tr.where()["xyz"])
    q = tr.joints()[0]                                   # 3) straight down, tilt kept
    k, a = tr._axis(q)
    plan, why = tr._axis_line(q, G, a, k)
    if plan is None:                                     #    else the planned line, run downward
        to_top, why2 = tr.joint_path(q, up[-1], pick=True)
        if to_top is not None:
            plan = list(to_top) + list(up[-2::-1]) + [qG]
        else:
            return Result(False, f"cannot go straight down to the grip height ({why})", tr.where()["xyz"])
    why = tr._execute(np.array(plan), speed=0.02, settle=False)
    note = f" (tilted {t_use} deg)" if t_use else ""
    if why and "possible collision" in why:              # stopped on the load: close there
        note += f" (stopped {(tr.where()['xyz'][2] - G[2])*100:.1f} cm high: {why})"
    elif why:
        return Result(False, f"going down: {why} (not closing)", tr.where()["xyz"])
    g = close_firm(tr)                                   # 4) close
    held = g > tr.s["gripper_closed"] + tr.s["hold_threshold"]
    q = tr.joints()[0]                                   # 5) straight back up
    p = tr.fk(q)[:3, 3]
    k, a = tr._axis(q)
    plan, _ = tr._axis_line(q, np.array([p[0], p[1], T[2]]), a, k)
    if plan is not None:
        tr._execute(np.array(plan), speed=0.02)
    else:
        tr.move_to(p[0], p[1], T[2])
    g_after = tr.joints()[1]
    if held and g_after < g - 4:
        return Result(False, f"gripped it (gripper at {g:.0f}) but it slipped out while lifting "
                      f"(gripper now {g_after:.0f})", tr.where()["xyz"])
    msg = f"{'holding the object' if held else 'gripper closed on nothing'} (gripper at {g:.0f}){note}"
    return Result(held, msg, tr.where()["xyz"])


class LargePick:
    def __init__(self, ag):
        self.ag = ag
        self.reset()

    def reset(self):
        self.last = None        # (picture centre, move (across, out) cm) of the last move
        self.samples = []       # [(move (across, out) cm, picture shift (x, y))]
        self.view_z = None      # the height large_above set (large_centre keeps it)

    @property
    def tr(self):
        return self.ag.tr

    def demo(self):
        return self.ag.act_demo(("largepick",))

    def outline(self):
        """((dx, dy) off the box in box widths/heights, size vs the box, centre, box centre,
        angle or None), or (None, reason). With the model's "cube_obb" (centre, length and
        width along the object's own sides, turn) the size is judged from the object's own
        sides, so a turned object does not look too big; else from cube_px."""
        b = self.demo()["box"]
        bw, bh = b[2] - b[0], b[3] - b[1]
        bc = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
        obb = getattr(self.ag, "cube_obb", None)
        if obb is not None:
            try:
                cx, cy, ln, wd, ang = (float(v) for v in obb)
                if ln > 0 and wd > 0:
                    c = np.array([cx, cy])
                    big, small = max(bw, bh), min(bw, bh)
                    size = (max(ln, wd) / big + min(ln, wd) / small) / 2
                    return (((c[0] - bc[0]) / bw, (c[1] - bc[1]) / bh), size, c, bc, ang), ""
            except (TypeError, ValueError):
                pass
        px = getattr(self.ag, "cube_px", None)
        if px is None:
            return None, 'needs "cube_px" in the same reply: your outline of the object in the picture'
        try:
            x0, y0, x1, y1 = (float(v) for v in px)
        except (TypeError, ValueError):
            return None, "cube_px must be [x0, y0, x1, y1] (fractions of the picture)"
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        size = ((x1 - x0) / bw + (y1 - y0) / bh) / 2
        return (((c[0] - bc[0]) / bw, (c[1] - bc[1]) / bh), size, c, bc, None), ""

    def at_view(self):
        if self.view_z is None:
            return "large_above first"
        if abs(self.tr.where()["xyz"][2] - self.view_z) > 0.02:
            return "the jaws are off the view height: large_above first"
        if abs(arm_tilt(self.tr) - self.demo()["view_tilt_deg"]) > 8:
            return "the gripper is not at the view pose's tilt (moved since): large_above first"
        return ""

    # ------------------------------------------------------------------ checks
    def check(self, act, args):
        ag, d = self.ag, self.demo()
        if ag.held:
            return "already holding something"
        if not d:
            return 'name the large pick demo first ("demo": "largepick_<object>")'
        if act == "large_above":
            return None
        why = self.at_view()
        if why:
            return why
        o, why = self.outline()
        if o is None:
            return why
        (dx, dy), size, _, _, ang = o
        tol = ag.run_cfg.get("largepick_center_tol", 0.1)
        if act == "large_centre":
            if abs(dx) <= tol and abs(dy) <= tol:
                return (f"already centred on the box (within {tol*100:.0f}%): largepick if it is "
                        "about the box's size")
            return None
        if act == "largepick":
            smin = ag.run_cfg.get("largepick_size_min", 0.8)
            smax = ag.run_cfg.get("largepick_size_max", 1.25 if ang is not None else 1.5)
            why = []
            if abs(dx) > tol or abs(dy) > tol:
                why.append(f"it is {dx*100:+.0f}% / {dy*100:+.0f}% of the box off (left-right / "
                           "up-down): large_centre")
            if not smin <= size <= smax:
                why.append(f"it is {size:.2f}x the box's size (the demo's object looks {smin} to "
                           f"{smax}x): is it the right object?"
                           + ("" if ang is not None else " (if it is turned, give cube_obb: its own "
                              "length and width)"))
            if why:
                return "not picking yet: " + "; ".join(why)
            if ag.n_pick >= ag.run_cfg["max_pick_attempts"]:
                return "no grasp attempts left; finish with done"
            from agent import MARK_KINDS
            unmarked = [k for k in MARK_KINDS if ag.uses(k) and not getattr(ag, k + "_spot", None)]
            if unmarked and not args.get("no_mark"):
                return ("mark the " + " and ".join(unmarked) + " spot first (a held object hides the "
                        "picture); or largepick with args {\"no_mark\": true} if this job needs none")
        return None

    # ------------------------------------------------------------------ actions
    def do(self, act, a):
        if act == "large_above":
            return self.above(a["angle_deg"], a["out_cm"])
        if act == "large_centre":
            return self.centre()
        if act == "largepick":
            return self.grasp()
        return Result(False, f"unknown large pick action {act}", self.tr.where()["xyz"])

    def above(self, angle_deg, out_cm):
        from agent import from_cyl
        tr, ag, d = self.tr, self.ag, self.demo()
        self.reset()
        if tr.joints()[1] < tr.s["gripper_open"] - 5:
            tr.set_gripper(tr.s["gripper_open"])
        x, y, _ = from_cyl(angle_deg, out_cm, 0, ag.table_z)
        used = {}
        why = view_pose(tr, ag.table_z, d, x, y, used)
        if why:
            return Result(False, f"cannot get to the view pose for {angle_deg:+.0f} deg, {out_cm:.0f} cm "
                          f"out: {why}", tr.where()["xyz"])
        self.view_z = tr.where()["xyz"][2]
        s = used.get("shift_cm", 0)
        note = (f" (the estimate was out of reach: view placed {abs(s):.0f} cm "
                f"{'further out' if s > 0 else 'nearer the base'})") if s else ""
        return Result(True, f"at the demo's view pose for {angle_deg:+.0f} deg, {out_cm:.0f} cm out{note}, "
                      "jaws open: large_centre onto the object (it moves back and forth to fit), then "
                      "largepick", tr.where()["xyz"])

    def _dirs(self):
        x, y, _ = self.tr.where()["xyz"]
        ang = math.atan2(y, x)
        return (np.array([-math.sin(ang), math.cos(ang), 0.0]),
                np.array([math.cos(ang), math.sin(ang), 0.0]))

    def _level_move(self, across_cm, out_cm):
        """Move level by (across, out) cm keeping the demo's view: the height and the demo's tilt.
        '' or why not (never another tilt: the box would no longer mean the grip point)."""
        tr = self.tr
        q, _ = tr.joints()
        p = tr.fk(q)[:3, 3]
        ac, ou = self._dirs()
        P = p + (ac * across_cm + ou * out_cm) / 100
        why = tr.check_point(P)
        if not why:
            k, a = arm_tipped_axis(tr, P, self.demo()["view_tilt_deg"], q)
            q1 = tr.solve_axis_any(q, P, a, k)
            if q1 is not None:
                plan, why = tr.joint_path(q, q1, pick=True)
                if plan is not None:
                    return tr._execute(np.array(plan), speed=0.02)
            else:
                why = "out of the arm's reach with the demo's view"
        way = ("further out" if out_cm > 0.3 else "nearer the base" if out_cm < -0.3 else "to that side")
        return f"{why}: the object is out of the large pick's reach {way}"

    def centre(self):
        ag = self.ag
        o, _ = self.outline()
        _, _, c, bc, _ = o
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
            J, *_ = np.linalg.lstsq(M, S, rcond=None)
            try:
                mv = np.linalg.solve(J.T, bc - c) * ag.run_cfg.get("centre_gain", 0.7)
            except np.linalg.LinAlgError:
                mv = np.array([0.7, 0.0])
            lim = min(ag.run_cfg.get("centre_max_cm", 2.0), ag.run_cfg.get("fine_move_cm", 2.0))
            mv = np.clip(mv, -lim, lim)
            how = "measured"
        why = self._level_move(mv[0], mv[1])
        if why:
            return Result(False, f"cannot move there: {why}", self.tr.where()["xyz"])
        self.last = (c, tuple(float(v) for v in mv))
        return Result(True, f"moved across {mv[0]:+.1f} cm, out {mv[1]:+.1f} cm ({how}; the demo's view "
                      "kept)", self.tr.where()["xyz"])

    def grasp(self):
        ag = self.ag
        res = maneuver(self.tr, ag.table_z, self.demo())
        if res.ok or "closed on nothing" in res.reason or "slipped" in res.reason:
            ag.n_pick += 1
        self.reset()
        return res

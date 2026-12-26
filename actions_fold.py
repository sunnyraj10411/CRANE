"""Fold a towel: find two corners, carry one onto the other. Its own actions, kept apart from
the picks:

    fold_above {"angle_deg", "out_cm"}  go to the demo's view pose for a corner at about that
                                         spot (the survey's estimate), jaws open
    fold_centre {}                       move level until the corner is centred on the demo's
                                         green box (test moves first)
    mark_corner {}                       save this corner as the one to land on (no motion)
    corner_pick {}                       pinch the corner in view: straight down to the surface,
                                         close, lift lift_cm. The model then says from the
                                         picture whether the cloth is in the jaws ("holding")
    fold {}                              carry the pinched corner in an arc over the towel to the
                                         marked corner, let go just above it, go straight up,
                                         look at the result from the demo's view pose

A "corner" may also be a point on an EDGE: the middle of one edge carried onto the middle of the
opposite edge brings the whole side over at once.

One demo (of a corner) serves every corner and edge point: the picture is always taken from the same view pose, so the box
centre always means the same point on the surface, where the jaws will close (or let go).

The arc is as high as half the distance between the corners (a fold turns about the middle, so
the cloth neither drags nor is pulled), at most arc_max_cm. It is planned before the jaws
close, so a towel is not lifted that cannot be carried.
Taught with:
    teach_demo.py --action fold --object towel --view-cm 20 --view-tilt 39 --view-back 0 --grip-cm 0
"""
import math

import numpy as np

import actions_largepick as LP
from arm_geometry import arm_tipped_axis, arm_tilt, point
from translator import Result

ACTIONS = {"fold_above": ["angle_deg", "out_cm"], "fold_centre": [], "mark_corner": [],
           "corner_pick": [], "fold": []}
TILTS = (0, 10, 20, 30, 40, 50, 60)     # pinching: nearest straight down first
TILT_STEPS = (0, 5, -5, 10, -10, 15, -15, 20, -20)   # carrying: change per waypoint, smallest first
MIN_APART = 0.05                        # corners nearer than this are taken for the same one (m)
MAX_BUMP = 0.015                        # a square recorded this much higher than the squares around
                                        #   it: the jaws could not get down to the cloth there (m)
MAX_RAISED = 0.06                       # ... or this much over the table: a container, not the table

PROMPT = (
    '- "fold_above" args {"angle_deg", "out_cm"}: fold only: go to the view pose for the towel\n'
    '  corner or edge point at about that spot (your survey estimate), jaws open.\n'
    '- "fold_centre" args {}: fold only: move level until the corner or edge point (cube_px) is\n'
    '  centred on the green box. cube_px outlines only a small PIECE of the towel, as large as the\n'
    '  green box, its middle on the cloth just inside: the end of a corner with its tip inside, or\n'
    '  a piece of an edge with the edge line inside. Never the whole towel. Keep to the same piece\n'
    '  from step to step.\n'
    '- "mark_corner" args {}: fold only, no motion: this centred corner or edge point is the one to\n'
    '  land ON.\n'
    '- "corner_pick" args {}: fold only: pinch the centred corner or edge point (the one to LIFT)\n'
    '  and lift it a little.\n'
    '- "fold" args {}: holding the towel: carry it over to the marked place, let go, go up and look.\n')

DEMO_LINE = (
    '- fold_<towel>: folds by carrying one place of the towel\'s border onto another, with its own\n'
    '  actions (never centre, approach or grasp). The two places are a PAIR that meets when the towel\n'
    '  is folded; to fold in half, either\n'
    '    the MIDDLE of one edge and the middle of the opposite edge (best: the whole side comes over\n'
    '    at once), or\n'
    '    two neighbouring corners, the two ends of one LONG side.\n'
    '  Never a corner with an edge middle. Take the pair that is in reach and clear to see; if one\n'
    '  is refused, try the other. Name the demo in every reply. First the place to land ON:\n'
    '  "fold_above" its angle and distance, "fold_centre" until centred, "mark_corner". Then the place\n'
    '  to LIFT: "fold_above", "fold_centre" until centred, "corner_pick", answer "holding", then\n'
    '  "fold". Judge the fold from the picture afterwards: if a corner of the lifted side stayed\n'
    '  behind, fold that corner onto its own neighbour the same way (mark, pick, fold).\n')

SURVEY = (
    "\n\nFor a fold: list the two places of the towel's border that will meet as two objects of their "
    "own, named so they cannot be confused: either the middles of two opposite edges (best, e.g. "
    "\"towel left edge middle\" and \"towel right edge middle\"; to fold in half, the two SHORT edges) or "
    "two neighbouring corners at the ends of one long side (e.g. \"towel corner far left\"). The place "
    "to lift has role \"pick\", the place it lands on role \"destination\", each with the position of "
    "that PLACE, not of the towel. Prefer places 22 to 32 cm out: nearer or farther ones may be out of "
    "the arm's reach.")


def _reach(tr, q, P, tilts):
    """The first tilt in `tilts` at which the jaw tips reach P: (joints, tilt) or (None, None)."""
    for t in tilts:
        if not -30 <= t <= 80:
            continue
        k, a = arm_tipped_axis(tr, P, t, q)
        q2, err, ang = tr._solve_axis(q, P, a, k)        # from where the arm is: quick, no jump
        if err > 0.003 or ang > 3.0:
            q2 = None
        if q2 is not None:
            return q2, t
    return None, None


def surface_z(tr, table_z, x, y):
    f = tr.floor_z(x, y)
    return table_z if f is None else f


def too_high(tr, table_z, x, y):
    """How the surface at (x, y) was recorded too high to pinch cloth on it, or ''. Compared with
    the squares around it (within 8 cm), not with one table height: in the arm's own
    coordinates the table slopes a few cm from near the base to far out."""
    f = tr.floor_z(x, y)
    if f is None:
        return "outside the recorded (safe) area"
    near = [tr.floor_z(x + dx, y + dy) for dx in np.arange(-0.09, 0.091, 0.03)
            for dy in np.arange(-0.09, 0.091, 0.03) if 0 < math.hypot(dx, dy) <= 0.08]
    near = [v for v in near if v is not None]
    bump = f - float(np.median(near)) if near else 0.0
    if bump > MAX_BUMP:
        return f"recorded {bump * 100:.1f} cm higher than the table around it"
    if f - table_z > MAX_RAISED:
        return f"recorded {(f - table_z) * 100:.1f} cm above the table"
    return ""


def pinch_plan(tr, table_z, d, G):
    """How to pinch the cloth at G: the tilt nearest straight down that reaches G and can go
    straight up from it. (tilt, top of the line, joints at G, joints after the lift) or
    (None, reason)."""
    q0 = tr.joints()[0]
    lift = d.get("lift_cm", 4.0) / 100
    for t in TILTS:
        k, a = arm_tipped_axis(tr, G, t, q0)
        qG = tr.solve_axis_any(q0, G, a, k)
        if qG is None:
            continue
        for h in (0.08, 0.06, max(lift, 0.045)):
            T = G + np.array([0.0, 0.0, h])
            if tr.check_point(T):
                continue
            up, _ = tr._axis_line(qG, T, a, k)
            if up is None:
                continue
            ql = min(up, key=lambda q: abs(tr.fk(q)[2, 3] - (G[2] + lift)))
            return (t, T, qG, ql), ""
    return None, "the arm cannot reach down to the cloth there and come straight back up"


def pinch(tr, d, G, plan):
    """Go over G, straight down, close, straight up lift_cm. Result (ok = the jaws closed)."""
    t, T, qG, _ = plan
    if tr.joints()[1] < tr.s["gripper_open"] - 5:
        tr.set_gripper(tr.s["gripper_open"])
    m = tr.move_to(*T)
    if not m.ok:
        return Result(False, f"cannot move over the corner ({m.reason}) (not closing)", tr.where()["xyz"])
    o = point(tr, t)
    if not o.ok:
        return Result(False, f"cannot tilt the gripper to {t} deg there ({o.reason}) (not closing)",
                      tr.where()["xyz"])
    q = tr.joints()[0]
    k, a = tr._axis(q)
    down, why = tr._axis_line(q, G, a, k)
    if down is None:
        down, why = tr.joint_path(q, qG, pick=True)
        if down is None:
            return Result(False, f"cannot go straight down to the cloth ({why}) (not closing)",
                          tr.where()["xyz"])
    why = tr._execute(np.array(down), speed=0.02)
    note = f" (tilted {t} deg)" if t else ""
    if why and "possible collision" in why:              # pressing on the cloth: close here
        note += f" (pressed on the surface {(tr.where()['xyz'][2] - G[2]) * 100:.1f} cm above the plan)"
    elif why:
        return Result(False, f"going down: {why} (not closing)", tr.where()["xyz"])
    LP.close_firm(tr)
    q = tr.joints()[0]
    p = tr.fk(q)[:3, 3]
    k, a = tr._axis(q)
    end = np.array([p[0], p[1], G[2] + d.get("lift_cm", 4.0) / 100])
    up, why = tr._axis_line(q, end, a, k)
    if up is None:
        return Result(True, f"jaws closed on the cloth, but not lifted ({why}){note}", tr.where()["xyz"])
    why = tr._execute(np.array(up), speed=0.02)
    return Result(True, f"jaws closed on the cloth and lifted {d.get('lift_cm', 4.0):.0f} cm{note}"
                  + (f"; the lift stopped early ({why})" if why else ""), tr.where()["xyz"])


def carry_plan(tr, d, q, B):
    """Joint waypoints for the arc from the jaws' place at q to B (above the marked corner, the
    release height), every one checked against the recorded workspace. (plan, height) or
    (None, reason)."""
    A = tr.fk(q)[:3, 3].copy()
    dist = float(np.linalg.norm(B[:2] - A[:2]))
    base = max(A[2], B[2])
    want = min(max(dist / 2, 0.04), d.get("arc_max_cm", 10.0) / 100)
    why = ""
    for rise in (want, want * 0.75, want * 0.5):         # lower where the arm cannot get that high
        n = max(4, int(math.ceil((dist + 2 * rise) / 0.015)))
        plan, qq, t, why = [], np.asarray(q, float), arm_tilt(tr, q), ""
        for i in range(1, n + 1):
            f = i / n
            s = (1 - math.cos(math.pi * f)) / 2          # half a circle seen from the side
            P = A + (B - A) * s
            P[2] += rise * math.sin(math.pi * f)
            bad = tr.check_point(P, pick=True)
            if bad:
                why = f"the way over passes a point that is {bad}"
                break
            q2, t2 = _reach(tr, qq, P, [t + x for x in TILT_STEPS])
            if q2 is None:
                why = (f"the arm cannot reach {math.hypot(P[0], P[1]) * 100:.0f} cm out, "
                       f"{(P[2] - base) * 100:.0f} cm above the start, on the way over")
                break
            seg, bad = tr.joint_path(qq, q2, pick=True)
            if seg is None:
                why = bad
                break
            plan += seg
            qq, t = q2, t2
        if not why:
            return plan, rise
    return None, why


def carry(tr, d, B):
    """Holding the cloth: the arc to B, open, straight up. (Result, let go?)"""
    q = tr.joints()[0]
    plan, rise = carry_plan(tr, d, q, B)
    if plan is None:
        return Result(False, f"cannot carry the corner there: {rise}; still holding it",
                      tr.where()["xyz"]), False
    why = tr._execute(np.array(plan), speed=0.05)
    if why:
        return Result(False, f"stopped on the way over: {why}; still holding the corner",
                      tr.where()["xyz"]), False
    off = float(np.linalg.norm(np.array(tr.where()["xyz"])[:2] - B[:2])) * 100
    tr.set_gripper(tr.s["gripper_open"])
    q = tr.joints()[0]
    p = tr.fk(q)[:3, 3]
    k, a = tr._axis(q)
    for h in (0.08, 0.05, 0.035):
        up, _ = tr._axis_line(q, p + np.array([0, 0, h]), a, k)
        if up is not None:
            tr._execute(np.array(up), speed=0.03)
            break
    else:
        tr.move_to(p[0], p[1], p[2] + 0.06)
    return Result(True, f"carried the corner over ({rise * 100:.0f} cm high) and let go {off:.1f} cm from "
                  "the marked place", tr.where()["xyz"]), True


class Fold(LP.LargePick):
    """Lines a corner up the way the large pick lines up its object (same view pose, same
    measured centring); everything else is the fold's own."""

    def __init__(self, ag):
        super().__init__(ag)
        self.corner = None        # the marked corner (x, y) to land on
        self.holding = False      # the jaws closed on a corner that is not let go yet

    def demo(self):
        return self.ag.act_demo(("fold",))

    def outline(self):
        keep = getattr(self.ag, "cube_obb", None)        # a corner has no long side: only the
        self.ag.cube_obb = None                          #   upright outline counts
        try:
            return super().outline()
        finally:
            self.ag.cube_obb = keep

    def tol(self):
        return self.ag.run_cfg.get("fold_center_tol", 0.25)

    def held_check(self, act):
        """While a corner is held only these make sense ('' = fine)."""
        if act in ("fold", "release", "done"):
            return ""
        return ('the towel is in the jaws: "fold" carries it to the marked place ("release" '
                "lets go of it here)")

    def check(self, act, args):
        ag, d = self.ag, self.demo()
        if act == "fold":
            if not (ag.held and self.holding):
                return "fold needs the towel in the jaws: corner_pick first"
            if self.corner is None:
                return "no place to land on is marked: release, then mark_corner before corner_pick"
            return ""
        if ag.held:
            return "already holding something"
        if not d:
            return 'name the fold demo first ("demo": "fold_<towel>")'
        if act == "fold_above":
            return ""
        why = self.at_view()
        if why:
            return why.replace("large_above", "fold_above")
        o, why = self.outline()
        if o is None:
            return why.replace("of the object", "of the corner or edge piece")
        (dx, dy), _, _, _, _ = o
        centred = abs(dx) <= self.tol() and abs(dy) <= self.tol()
        if act == "fold_centre":
            if centred:
                return ("already centred on the box: "
                        + ("mark_corner if this is the place to land on" if self.corner is None else
                           "corner_pick if this is the place to lift"))
            return ""
        if not centred:
            return (f"the outlined piece is {dx*100:+.0f}% / {dy*100:+.0f}% of the box off (left-right / "
                    "up-down): fold_centre")
        G = self.point_here()
        why = too_high(self.tr, ag.table_z, G[0], G[1])
        if why:                                          # the jaws cannot get down to the cloth
            return (f"this spot is {why}, so the jaws cannot get down to the cloth here; another "
                    "place may be fine: try another pair (edge middles or corners) before giving up")
        if act == "corner_pick":
            if self.corner is None:
                return ("mark the place to land on first (mark_corner): it cannot be found once the "
                        "cloth is in the jaws")
            if np.linalg.norm(G[:2] - self.corner) < MIN_APART:
                return ("this is the place you marked to land on: fold_above the OTHER one, the one "
                        "to lift")
            if ag.n_pick >= ag.run_cfg["max_pick_attempts"]:
                return "no grasp attempts left; finish with done"
        return ""

    def point_here(self):
        return LP.grip_point(self.tr, self.ag.table_z, self.demo())

    def land_point(self):
        x, y = self.corner
        d = self.ag.demos["fold"][self.name]
        return np.array([x, y, surface_z(self.tr, self.ag.table_z, x, y) + d.get("release_cm", 1.0) / 100])

    # ------------------------------------------------------------------ actions
    def do(self, act, a):
        ag, tr = self.ag, self.tr
        if act == "fold_above":
            r = self.above(a["angle_deg"], a["out_cm"])
            if r.ok:
                r.reason = r.reason.split(": large_centre")[0] + (
                    ": fold_centre on the corner or edge point, then "
                    + ("mark_corner (the place to land on)" if self.corner is None else
                       "corner_pick (the place to lift)"))
            return r
        if act == "fold_centre":
            r = self.centre()
            r.reason = r.reason.replace("the large pick's reach", "the arm's reach for this view")
            return r
        if act == "mark_corner":
            self.name = ag.focus[1]
            G = self.point_here()
            self.corner = G[:2].copy()
            self.reset()
            return Result(True, f"place to land on saved: {self.where_text()}. Now the place to "
                          "lift: fold_above it", tr.where()["xyz"])
        if act == "corner_pick":
            return self.pick()
        return self.fold()

    def where_text(self):
        from agent import cyl_text
        return cyl_text(np.array([self.corner[0], self.corner[1], self.ag.table_z]),
                        self.ag.table_z).split(", 0")[0]

    def pick(self):
        ag, tr, d = self.ag, self.tr, self.demo()
        G = self.point_here()
        plan, why = pinch_plan(tr, ag.table_z, d, G)
        if plan is None:
            return Result(False, f"{why} (not closing)", tr.where()["xyz"])
        over, why = carry_plan(tr, d, plan[3], self.land_point())   # can it be carried at all?
        if over is None:
            return Result(False, f"this place could be pinched but not carried to the marked one: "
                          f"{why} (not closing). Swap the two, or use another pair",
                          tr.where()["xyz"])
        r = pinch(tr, d, G, plan)
        if r.ok:
            ag.n_pick += 1
            self.holding = True
        self.reset()
        return r

    def fold(self):
        ag, tr = self.ag, self.tr
        d = ag.demos["fold"][self.name]
        B = self.land_point()
        ag.n_place += 1
        r, let_go = carry(tr, d, B)
        if not let_go:
            return r
        ag.held = self.holding = False
        ag.moved_objects = True
        tr.speed_scale = 1.0
        x, y = self.corner
        self.corner = None                               # the next pair gets its own mark
        why = LP.view_pose(tr, ag.table_z, d, x, y)      # look at the result
        self.reset()
        return Result(True, r.reason + "; " + ("the picture is taken from above it now" if not why else
                      "could not go back up to look (use look)") + ". Is the towel folded? If a corner of "
                      "the lifted side stayed behind, fold it onto its own neighbour too",
                      tr.where()["xyz"])

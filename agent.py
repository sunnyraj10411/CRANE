#!/usr/bin/env python3
"""Let a vision-language model (VLM) do a pick-and-place job with the SO-101, step by step.

  1. Survey: the arm replays the saved camera sweep (from sweep.py) and the VLM gets some
     of its pictures, each labelled with where the gripper was. It answers where the
     objects are (rough positions, in cm).
  2. Steps: each step the VLM gets the job, the survey result, one recorded example
     (optional), the current wrist picture (with a green box: where the object must be to
     pick it), where the gripper is, and the last few actions and their results. It
     answers with ONE action (JSON); the translator carries it out or refuses it.
  3. It stops when the VLM says "done", or at the limits in vlm_config.json
     (calls per job, pick and place attempts).

Which model answers is set in vlm_config.json ("active", or --profile). The model only
ever chooses positions and actions; the translator checks every move against the
recorded safe area.

Everything is saved in runs/run_000/ (and so on): each request (text + pictures),
each reply, each action and its result, and summary.json at the end. Replies are also
cached, so running the same requests again costs nothing (--replay uses only the cache).

Run (from ~/so101, with the Qwen server reachable at the address in vlm_config.json,
e.g. through:  ssh -N -L 8000:localhost:8000 you@<gpu-machine>):
  python3 agent.py --task "pick up the cube and put it in the bin"
  python3 agent.py --task "..." --example demos/ep_012      # with a one-shot example
  python3 agent.py --task "..." --profile qwen4-deepinfra    # another model
  python3 agent.py --task "..." --no-robot                  # test the model calls only:
        no arm; uses the newest sweep in surveys/ and a still picture as "the camera"
  python3 agent.py --show-box demos/ep_012/key_1_before_pick.jpg   # check the green box

Before the first run: python3 sweep.py once (with the settings you like), so a sweep
plan is saved for the survey to replay.
"""
import argparse, glob, html, json, math, os, re, shutil, sys, threading, time
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from translator import Translator, Result, ARM
import actions_sidepick as SP                    # side pick: its own actions
import actions_shake as SH                       # shake: its own action
import actions_push as PU                        # push: its own motion
import actions_largepick as LP                   # large pick: its own actions
import actions_rub as RB                         # rub: its own motion
import actions_fold as FO                        # fold a towel: its own actions
import actions_opendoor as OD                    # open a door by its handle: its own actions
from vlm_client import VLMClient, VLMError, parse_json_reply, image_jpeg_b64

ACTIONS = {
    "go_seen": ["picture"],                            # back to the pose of a survey picture
    "move_to": ["angle_deg", "out_cm", "up_cm"],       # + optional tilt_deg
    "move_rel": ["turn_deg", "out_cm", "up_cm"],       # + optional tilt_deg
    "approach": ["forward_cm"],                        # along the gripper (negative = back)
    "nudge": ["across_cm", "along_cm"],                # in the gripper's own frame
    "centre": [],                                      # the controller nudges the object onto the box
    "rotate": ["deg"],                                 # turn the jaws (wrist roll)
    "open": [],
    "grasp": [],
    "place": [],                                       # place demo: the marked place; else angle_deg + out_cm
    "mark_place": [],                                  # a place demo: save the lined-up target
    "mark_drop": [],
    "drop": [],                                        # or angle_deg + out_cm
    "push": [],                                        # a push demo: press the lined-up button
    "mark_rub": [],                                    # a rub demo: save the lined-up place
    "rub": [],                                         # holding the tool: rub the marked place
    "release": [],
    "look": [],                                        # + optional angle_deg (then the wide look)
    "review_survey": [],
    "survey": [],
    "done": ["success", "reason"],
}


# ------------------------------------------------------------------ helpers
def load_config(path, profile):
    cfg = json.load(open(path))
    name = profile or cfg["active"]
    if name not in cfg["profiles"]:
        sys.exit(f"No profile {name!r} in {path}; there are: {', '.join(cfg['profiles'])}")
    return name, cfg["profiles"][name], cfg["run"]


def table_height(tr):
    """The table: low among the recorded floors, but not the very lowest point."""
    floors = sorted(v[0] for v in tr.model["cells"].values())
    return floors[len(floors) // 10]


ORANGE = (0, 165, 255)


def draw_box(img, box, label=True, color=(0, 255, 0), text="pick here"):
    """The green box (fractions of width/height: x0, y0, x1, y1) on a copy of img; the
    orange drop box with color=ORANGE, text="drop here"."""
    out = img.copy()
    h, w = out.shape[:2]
    x0, y0, x1, y1 = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
    cv2.rectangle(out, (x0, y0), (x1, y1), color, 2)
    if label:
        cv2.putText(out, text, (x0, max(15, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return out


def cube_vs_box(cube, box, smin=0.7, smax=1.5, ignore_cut=False):
    """Compare the model's outline of the object (x0, y0, x1, y1 as fractions of the
    picture) with the green box. (dict, text) or (None, reason)."""
    try:
        x0, y0, x1, y1 = (float(v) for v in cube)
    except (TypeError, ValueError):
        return None, "cube_px must be four numbers [x0, y0, x1, y1] (fractions 0 to 1)"
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        return None, "cube_px must be [x0, y0, x1, y1] with 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1"
    bw, bh = box[2] - box[0], box[3] - box[1]
    # which picture edges the outline and the demo's box run off: a large object may run off
    # an edge in the demo picture too; there that is expected, and the size is judged from
    # the sides that are in view (the demo box is cut the same way, so centres still compare)
    at = (x0 <= 0.0, y0 <= 0.0, x1 >= 1.0, y1 >= 1.0)
    box_at = (box[0] <= 0.02, box[1] <= 0.02, box[2] >= 0.98, box[3] >= 0.98)
    like_demo = any(o and b for o, b in zip(at, box_at))
    w_ok = not ((at[0] and box_at[0]) or (at[2] and box_at[2]))
    h_ok = not ((at[1] and box_at[1]) or (at[3] and box_at[3]))
    ratios = ([(x1 - x0) / bw] if w_ok else []) + ([(y1 - y0) / bh] if h_ok else [])
    size = sum(ratios) / len(ratios) if ratios else ((x1 - x0) / bw + (y1 - y0) / bh) / 2
    dx = ((x0 + x1) - (box[0] + box[2])) / 2 / bw       # centre offset, in box widths
    dy = ((y0 + y1) - (box[1] + box[3])) / 2 / bh       # (+ = right / lower in the picture)
    # cut off only when the outline sits right at an edge the demo's box does not (outlines
    # up close are often a little loose); close to grasp height (ignore_cut) the object may
    # fill the picture
    cut = any(o and not b for o, b in zip(at, box_at)) and not ignore_cut
    t = (f"your outline of the object is {size:.2f}x the size of the green box"
         + (" (but it runs off the picture, so its real size is unknown: centre it first)" if cut else
            " (more than the box: too close)" if size > smax else
            " (larger than the box: fine if the object is turned, otherwise a little close)"
            if size > 1.15 else
            " (less than the box: too far)" if size < smin else " (about the box's size)")
         + f"; its centre is {abs(dx)*100:.0f}% of a box width {'right' if dx > 0 else 'left'} and "
         f"{abs(dy)*100:.0f}% of a box height {'lower' if dy > 0 else 'higher'} in the picture than "
         "the box centre" + ("; it runs off the edge of the picture" if cut else
                             "; it runs off the picture where the demo's box does too (as taught)"
                             if like_demo else ""))
    far_off = cut or abs(dx) > 0.5 or abs(dy) > 0.5
    return {"size": size, "dx": dx, "dy": dy, "cut": cut, "far_off": far_off}, t


TURNED_ROT = """A TURNED object: the demo cube sat square to the jaws. If the object in the picture is turned
(its edges slanted), its outline is wider and taller than the same object square-on, up to
1.4x the box when the jaws are around it. Do not back away to make it smaller. As the LAST
step before grasping, once it is centred and the jaws are close, turn the jaws with
"rotate" until its edges are square to the picture's edges, as in the demo picture (the
camera turns with the jaws). Then re-centre with nudge if needed, and grasp. If it will not
square up within the turning range, grasp anyway: the moving jaw squares it up against the
fixed one as it closes."""
TURNED_PLAIN = """A TURNED object: the demo cube sat square to the jaws. If the object in the picture is turned
(its edges slanted), its outline is wider and taller than the same object square-on, up to
1.4x the box when the jaws are around it. That is fine: centre it on the box and do not back
away to make it smaller. The jaws do not need to turn; the moving jaw squares it up against
the fixed one as it closes."""


DEMO_STYLE = {"pick": ((0, 255, 0), "pick here"), "push": ((0, 255, 0), "push here"),
              "sidepick": ((0, 255, 0), "side pick here"),
              "largepick": ((0, 255, 0), "large pick here"),
              "fold": ((0, 255, 0), "corner here"),
              "opendoor": ((0, 255, 0), "handle here"),
              "drop": ((0, 165, 255), "drop here"), "rub": ((255, 128, 0), "rub here"),
              "place": ((255, 255, 0), "place here"), "held": ((255, 0, 255), "held like this")}
MARK_KINDS = ("drop", "rub", "place")                  # demos marked before the pick
MARK_COLOUR = {"drop": "orange", "rub": "blue", "place": "cyan"}
DEMO_LABEL = {
    "pick": "Demo {name}: the picture just before \"grasp\" ({obj} in the GREEN box). Line {obj} up like this, then grasp:",
    "sidepick": "Demo {name}: the side pick's picture, taken FROM ABOVE ({obj} in the GREEN box, gripper pointing down, jaws open). Line {obj} up like this with side_centre (same place, about the same size), then sidepick: the robot then takes it from the side by itself:",
    "largepick": "Demo {name}: the large pick's picture, taken from HIGH UP with the gripper tilted toward it ({obj} in the GREEN box, jaws open). Line {obj} up like this with large_centre (same place, about the same size), then largepick: the robot then picks it by itself:",
    "fold": "Demo {name}: one corner of the {obj} seen from the fold's view pose (the corner's END in the GREEN box, jaws open). Bring a corner to this place in the picture with fold_centre, whichever way it points; an edge point goes to the same place, the edge line inside the box and the box middle on the cloth. Then mark_corner (to land on) or corner_pick (to lift):",
    "opendoor": "Demo {name}: the {obj}'s door handle seen from the view pose (the whole handle bar in the GREEN box, jaws open). Line it up like this with door_centre, then open_door: the robot then opens the door by itself:",
    "push": "Demo {name}: the picture just before \"push\" ({obj} in the GREEN box, jaws closed). Line it up like this, then push:",
    "drop": "Demo {name}: the picture from where a good drop was made ({obj}'s opening in the ORANGE box). Mark it like this BEFORE picking:",
    "place": "Demo {name}: the picture from where a good place was made ({obj}, the target, in the CYAN box, jaws open; the place motion goes forward from here). Line it up and mark it like this BEFORE picking:",
    "rub": "Demo {name}: the picture from where to rub ({obj}'s area in the BLUE box). Mark it like this BEFORE picking the tool:",
}

DEMO_TEXT = """DEMOS. Each demo picture above is named <action>_<object>. Add "demo": "<name>" to your reply
to say which one you are working on; the current picture then shows that demo's box (green:
pick or push, orange: drop, blue: rub, cyan: place). Demos loaded: {names}.
- pick_<object>: open, line the object up with its green box ("centre", "approach" 1 to 2 cm,
  "centre" ...) until the "Now" line says the end point is at most {near} cm ahead, then "grasp".
{sidepick_line}- push_<object>: line the button up on its green box at about the box's size (as in the demo picture;
  the jaws are closed by "push"), then "push": the controller goes the demo's push distance straight
  down (stopping early if it meets resistance) and goes back up.
- drop_<object>, place_<object> and rub_<object> must be MARKED BEFORE picking anything (a held object hides the
  picture, so they cannot be found later). Name the demo, "go_seen" the survey picture that
  shows the place, then follow it in the picture: while a drop or rub place is unmarked,
  "centre" holds the demo's height and tilt with the jaws open. A place target is lined up
  like a pick: "centre" and "approach" until the "Now" line says the release point is within
  the demo's distance (approach cannot go closer than that), then "mark_place". Add "bin_px": [x0, y0, x1, y1], your outline of the
  opening (drop), of the target (place) or of the area to rub (rub), and use "centre" until it
  is centred; then "mark_drop", "mark_place" or "mark_rub". If it is not in the picture: "look"
  (no args) from there.
- After the grasp, do NOT look for the marked places (they cannot be seen): "drop" goes back
  to the marked drop spot and lets go; "rub" goes back to the marked rub spot, lowers the held
  tool to the demo's contact height, strokes back and forth and lifts. "place": the current
  picture shows the place demo's MAGENTA box (where the held object sat in its held picture);
  add "held_px": [x0, y0, x1, y1], your outline of the held object in the current picture, in
  the same reply: the controller goes back to the marked place, shifts by how far the object
  sits off that box, and lets go. After every grasp (grasp, largepick, sidepick) the next
  reply must add "holding": true or "holding": false, judged from the current picture: is the
  object between the jaws? The gripper reading is not used for this. Send "holding": false
  later too if you see that a held object has fallen out.
  Grasp is refused while a drop, place or rub demo is
  unmarked, unless you give "grasp" args {{"no_mark": true}} (the job needs none of them).
"""

DROP_NO_DEMO = """Order of work when the object goes into a container:
A. Find the container: "go_seen" the survey picture that shows it, then come to a few cm
   above its rim (the raised areas list gives its height). Bring its opening between the
   jaws in the picture (move_rel), then "mark_drop".
B. Pick the object (below).
C. "drop" (no args), then "release". Check the pictures that the object went in.
"""


class PictureShifts:
    """How the object's outline moves in the picture for each kind of move, measured from
    the model's own cube_px before and after its moves (no camera calibration). Only moves
    along one axis at a time are used for the table; it is cleared when the tilt changes."""
    AXES = {"turn": ("turn", "deg"), "out": ("out", "cm"), "up": ("up", "cm"), "approach": ("approach", "cm"),
            "across": ("nudge across", "cm"), "along": ("nudge along", "cm"), "rotate": ("rotate", "deg")}
    FRAME_AXES = ("across", "along", "approach", "rotate")    # hold whatever the tilt or jaw angle

    def __init__(self):
        self.samples = {}                  # axis -> list of (dx, dy, size ratio) per unit
        self.tilt = None
        self.pending = None                # (move desc, axis or None, amount, outline before)
        self.since_seen = []               # moves made since the object was last outlined
        self.note = None                   # text for the next step
        self.turn_samples = []             # change of the model's cube_turn_deg per +1 deg rotate
        self.turn_est = None               # the model's latest cube_turn_deg
        self.nudge_obs = []                # (across_cm, along_cm, dx, dy) of recent nudges
        self.X = None                      # running estimate: picture shift per +1 cm (across,
                                           #   along), as rows; corrected after every nudge
        self.gain_f, self.prev_err, self.err_step = 1.0, None, None   # centre's step guard

    @staticmethod
    def centre(cube):
        x0, y0, x1, y1 = (float(v) for v in cube)
        return (x0 + x1) / 2, (y0 + y1) / 2, max(1e-6, (x1 - x0) * (y1 - y0)) ** 0.5

    @staticmethod
    def word(v, pos, neg):
        return f"{abs(v):.2f} {pos if v > 0 else neg}"

    def seen(self, cube, turn=None):
        """The model outlined the object in the current picture (or None if not), and gave
        turn = its estimate of how far the object is turned from square (cube_turn_deg)."""
        notes = []
        if (turn is not None and self.pending and self.pending[1] == "rotate"
                and self.pending[4] is not None and abs(self.pending[2]) > 1e-6):
            d = turn - self.pending[4]
            notes.append(f"Your cube_turn_deg went from {self.pending[4]:+.0f} to {turn:+.0f} after "
                         f"{self.pending[0]}.")
            self.turn_samples.append(d / self.pending[2])
        if cube is not None and self.pending and self.pending[3] is not None:
            desc, axis, amount, before = self.pending[:4]
            cx, cy, s = self.centre(cube)
            bx, by, bs = before
            dx, dy, r = cx - bx, cy - by, s / bs
            notes.append(f"Measured from your outlines: the move {desc} moved the object's outline "
                         f"{self.word(dx, 'right', 'left')} and {self.word(dy, 'down', 'up')} in the "
                         f"picture (fractions of the picture) and changed its size x{r:.2f}.")
            if axis and abs(amount) > 1e-6:
                self.samples.setdefault(axis, []).append((dx / amount, dy / amount, r ** (1 / amount)))
            vec = self.pending[5] if len(self.pending) > 5 else None
            if vec is not None and math.hypot(*vec) > 0.1:
                self.nudge_obs = (self.nudge_obs + [(vec[0], vec[1], dx, dy)])[-6:]
                if self.X is not None:             # correct the estimate along the move just made,
                    v = np.array(vec, float)       #   keeping what it knows about other directions
                    X = self.X + np.outer(v, np.array([dx, dy]) - v @ self.X) / float(v @ v)
                    if abs(np.linalg.det(X)) > 1e-5 and np.linalg.cond(X) < 50:
                        self.X = X
        self.missing = cube is None
        if cube is not None:
            self.since_seen = []
        table = self.table()
        if table:
            notes.append(table)
        self.note = " ".join(notes) or None
        self.outline = self.centre(cube) if cube is not None else None
        self.turn_est = turn if cube is not None else None

    def vanish_text(self):
        """If the object was not outlined last time: the moves made since it was."""
        if not getattr(self, "missing", False) or not self.since_seen:
            return ""
        moves = "; ".join(d for d, _ in self.since_seen)
        back = "; ".join(r for _, r in reversed(self.since_seen) if r)
        return (f"You did not outline the object in your last reply (not in the picture?). It was "
                f"last outlined before these moves: {moves}."
                + (f" Undoing them ({back}) should bring it back into view." if back else ""))

    def moved(self, act, args, tilt, before_xyz, after_xyz, ok, step=None, roll_change=0.0):
        """Record the move just made (only small corrections are measured)."""
        if self.tilt is None or abs(tilt - self.tilt) > 5 or abs(roll_change) > 1e-6:
            # moves around the base change meaning with the tilt and the jaw angle; moves in
            # the gripper's own frame (nudge, approach, rotate) do not
            self.samples = {k: v for k, v in self.samples.items() if k in self.FRAME_AXES}
            self.tilt = tilt
        if act == "move_rel":
            t, o, u = cyl_delta(before_xyz, after_xyz)
            nz = [k for k in ("turn_deg", "out_cm", "up_cm") if abs(float(args.get(k, 0))) > 1e-6]
            axis = {"turn_deg": "turn", "out_cm": "out", "up_cm": "up"}[nz[0]] if len(nz) == 1 else None
            amount = {"turn": t, "out": o, "up": u}.get(axis, 0.0)
            def parts(sign):
                v = [(n, sign * x, un) for n, x, un in (("turn", t, "deg"), ("out", o, "cm"), ("up", u, "cm"))
                     if abs(x) >= 0.05]
                return "move_rel " + (", ".join(f"{n} {x:+.1f} {un}" for n, x, un in v) or "(no motion)")
            desc = parts(1) + (f" (step {step})" if step else "")
            rev = parts(-1)
        elif act in ("nudge", "centre"):
            ac, al = float(args["across_cm"]), float(args["along_cm"])
            d = float(np.linalg.norm(np.asarray(after_xyz) - np.asarray(before_xyz))) * 100
            want = math.hypot(ac, al)
            f = d / want if want > 1e-6 else 0.0          # the part actually done
            ac, al = ac * f, al * f
            axis = "across" if abs(al) < 1e-6 else "along" if abs(ac) < 1e-6 else None
            amount = ac if axis == "across" else al if axis == "along" else 0.0
            desc = f"nudge across {ac:+.1f} cm, along {al:+.1f} cm" + (f" (step {step})" if step else "")
            rev = f"nudge across {-ac:+.1f} cm, along {-al:+.1f} cm"
        elif act == "rotate":
            amount, axis = float(roll_change), "rotate"
            desc = f"rotate {amount:+.0f} deg" + (f" (step {step})" if step else "")
            rev = f"rotate {-amount:+.0f} deg"
        elif act == "approach":
            d = float(np.linalg.norm(np.asarray(after_xyz) - np.asarray(before_xyz))) * 100
            amount = d if float(args["forward_cm"]) >= 0 else -d
            axis, rev = "approach", f"approach {-amount:+.1f} cm"
            desc = f"approach {amount:+.1f} cm" + (f" (step {step})" if step else "")
        else:
            if act in ("go_seen", "move_to", "look", "grasp", "drop", "place", "release", "survey"):
                self.pending, self.since_seen = None, []          # a big change: start again
                self.X, self.gain_f, self.prev_err = None, 1.0, None
            return
        if not ok and abs(amount) < 1e-3:
            self.pending = None
            return
        vec = (ac, al) if act in ("nudge", "centre") else None
        self.pending = (desc, axis, amount, getattr(self, "outline", None), self.turn_est, vec)
        self.since_seen.append((desc, rev))

    def nudge_matrix(self, prior):
        """2x2: picture shift (dx, dy) per +1 cm of (across, along), as rows. From recent
        nudges when they span both directions, else per axis from single-axis nudges, else
        from prior (axis -> (dx, dy) or None); once one is known it becomes the running
        estimate, corrected after every nudge. Returns (matrix or None, how, axis to probe)."""
        if self.X is not None:
            return self.X.copy(), "measured", None
        X, how, probe = self._first_matrix(prior)
        if X is not None:
            self.X = np.array(X, float)
        return X, how, probe

    def _first_matrix(self, prior):
        if len(self.nudge_obs) >= 2:
            A = np.array([o[:2] for o in self.nudge_obs], float)
            B = np.array([o[2:] for o in self.nudge_obs], float)
            if np.linalg.matrix_rank(A, tol=0.2) == 2:
                X = np.linalg.lstsq(A, B, rcond=None)[0]
                if abs(np.linalg.det(X)) > 1e-5 and np.linalg.cond(X) < 15:
                    return X, "measured", None
        rows, how = [], "measured"
        for k in ("across", "along"):
            v = self.samples.get(k)
            if v:
                rows.append((sum(a for a, _, _ in v) / len(v), sum(b for _, b, _ in v) / len(v)))
            elif prior.get(k) is not None:
                rows.append(prior[k]); how = "expected"
            else:
                return None, None, k
        X = np.array(rows, float)
        if abs(np.linalg.det(X)) < 1e-5 or np.linalg.cond(X) > 15:
            return None, None, "along" if self.samples.get("across") else "across"
        return X, how, None

    def table(self):
        if not self.samples:
            return ""
        rows = []
        for axis in ("across", "along", "approach", "rotate", "turn", "out", "up"):
            v = self.samples.get(axis)
            if not v:
                continue
            dx = sum(a for a, _, _ in v) / len(v)
            dy = sum(b for _, b, _ in v) / len(v)
            r = math.exp(sum(math.log(max(c, 1e-6)) for _, _, c in v) / len(v))
            name, unit = self.AXES[axis]
            extra = ""
            if axis == "rotate" and self.turn_samples:
                t = sum(self.turn_samples) / len(self.turn_samples)
                extra = f" and changes your cube_turn_deg by {t:+.1f}"
            rows.append(f"{name} +1 {unit} -> object moves {self.word(dx, 'right', 'left')}, "
                        f"{self.word(dy, 'down', 'up')}, size x{r:.2f}{extra} (from {len(v)} move"
                        f"{'s' if len(v) > 1 else ''}); the opposite sign moves it the opposite way")
        if not rows and self.turn_samples:
            t = sum(self.turn_samples) / len(self.turn_samples)
            rows.append(f"rotate +1 deg -> your cube_turn_deg changes by {t:+.1f}")
        return ("Measured, how your moves shift the object in the picture (nudge, approach and "
                "rotate hold at any tilt; turn/out/up only at this tilt and jaw angle): "
                + "; ".join(rows) + ". Use this, not guesses, to choose the next move.")


def camera_tilt_deg(tr, q):
    """How far the gripper points away from straight down (0 = down, 90 = level)."""
    T = tr.fk(q)
    x, y = T[0, 3], T[1, 3]
    k = int(np.argmin(tr.target_R(x, y)[2, :]))      # the gripper's pointing axis
    return math.degrees(math.acos(max(-1.0, min(1.0, -T[2, k]))))


def cm(v):
    return round(float(v) * 100, 1)


# Positions for the model are cylindrical, around the robot base:
#   angle_deg  around the base: 0 = straight ahead, positive = counterclockwise seen from
#              above (toward the robot's left)
#   out_cm     distance from the base's turning axis
#   up_cm      height above the table
def cyl(p, table_z):
    """(angle_deg, out_cm, up_cm) of a point p (metres)."""
    return (round(math.degrees(math.atan2(p[1], p[0])), 1), round(math.hypot(p[0], p[1]) * 100, 1),
            round((p[2] - table_z) * 100, 1))


def cyl_text(p, table_z):
    a, r, u = cyl(p, table_z)
    return f"angle {a:+.0f} deg, {r} cm out, {u} cm up"


def from_cyl(angle_deg, out_cm, up_cm, table_z):
    a = math.radians(angle_deg)
    return np.array([out_cm / 100 * math.cos(a), out_cm / 100 * math.sin(a), table_z + up_cm / 100])


def cyl_delta(p0, p1):
    """A move from p0 to p1: (turn_deg counterclockwise, out_cm, up_cm)."""
    a0, a1 = math.atan2(p0[1], p0[0]), math.atan2(p1[1], p1[0])
    da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
    return (math.degrees(da), (math.hypot(p1[0], p1[1]) - math.hypot(p0[0], p0[1])) * 100,
            (p1[2] - p0[2]) * 100)


def rel_target(p, turn_deg, out_cm, up_cm):
    """p turned turn_deg around the base (counterclockwise), out_cm further out, up_cm higher."""
    r, a = math.hypot(p[0], p[1]) + out_cm / 100, math.atan2(p[1], p[0]) + math.radians(turn_deg)
    return np.array([r * math.cos(a), r * math.sin(a), p[2] + up_cm / 100])


def result_text(res, table_z):
    """The translator's report, with the position in the model's terms."""
    head = "done" if res.ok else "REFUSED"
    tail = f"  (now at {cyl_text(res.position, table_z)})" if len(res.position) == 3 else ""
    return f"{head}{': ' + res.reason if res.reason else ''}{tail}"


def raised_patches(tr, table_z, min_up=0.04):
    """Groups of recorded squares whose recorded surface is at least min_up above the
    table (things that were recorded high, e.g. a bin or a stack of books), each as
    (angle range deg, out range cm, highest cm up). Just the workspace data."""
    c = tr.model["cell_m"]
    high = {}
    for key, v in tr.model["cells"].items():
        if v[0] > table_z + min_up:
            i, j = map(int, key.split(","))
            high[(i, j)] = v[0]
    groups, seen = [], set()
    for start in high:
        if start in seen:
            continue
        stack, cells = [start], []
        seen.add(start)
        while stack:
            i, j = stack.pop()
            cells.append((i, j))
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    n = (i + di, j + dj)
                    if n in high and n not in seen:
                        seen.add(n)
                        stack.append(n)
        if len(cells) < 2:                             # a single square: likely noise
            continue
        pts = [((i + 0.5) * c, (j + 0.5) * c) for i, j in cells]
        angs = [math.degrees(math.atan2(y, x)) for x, y in pts]
        outs = [math.hypot(x, y) * 100 for x, y in pts]
        top = max(high[cl] for cl in cells)
        groups.append((min(angs), max(angs), min(outs), max(outs), (top - table_z) * 100))
    groups.sort(key=lambda g: (g[0] + g[1]) / 2)
    return groups


def raised_text(tr, table_z):
    g = raised_patches(tr, table_z)
    if not g:
        return "none"
    return "; ".join(f"angle {a0:+.0f} to {a1:+.0f} deg, {r0:.0f} to {r1:.0f} cm out, up to {h:.0f} cm up"
                     for a0, a1, r0, r1, h in g)


ACTIONS.update(SP.ACTIONS)
ACTIONS.update(SH.ACTIONS)
ACTIONS.update(LP.ACTIONS)                             # side pick: actions_sidepick.py
ACTIONS.update(FO.ACTIONS)
ACTIONS.update(OD.ACTIONS)
MOTION_ACTIONS = {"go_seen", "side_above", "side_centre", "sidepick", "side_place", "shake",
                  "large_above", "large_centre", "largepick", "move_to", "move_rel", "approach", "nudge", "centre", "rotate", "open", "grasp", "place", "drop",
                  "release", "fold_above", "fold_centre", "corner_pick", "fold",
                  "door_above", "door_centre", "open_door"}


class MotionClip:
    """While an action runs, keeps a wrist picture about every 0.1 s together with the
    robot state the translator last read (no extra reads of the servos)."""

    def __init__(self, agent):
        self.agent, self.frames, self.running, self.thread = agent, [], False, None

    def start(self):
        self.frames, self.running = [], True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            st = self.agent.last_state
            self.frames.append((self.agent.cam.fresh(1) if hasattr(self.agent.cam, "fresh") else None, st))
            time.sleep(0.1)

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join()
        st = self.agent.last_state
        self.frames.append((self.agent.cam.fresh(), st))      # the end, after it settled

    def three(self):
        """(start, middle, end) frames with their states."""
        f = [x for x in self.frames if x[0] is not None]
        if not f:
            return []
        return [f[0], f[len(f) // 2], f[-1]]


class StillCamera:
    """Stands in for the wrist camera in --no-robot mode: always the same picture."""

    def __init__(self, path):
        self.frame = cv2.imread(path) if path else None
        if self.frame is None:
            self.frame = np.full((480, 640, 3), 90, np.uint8)

    def fresh(self, n=4):
        return self.frame.copy()

    def close(self):
        pass


# ------------------------------------------------------------------ the agent
class Agent:
    def __init__(self, a):
        self.a = a
        self.profile_name, self.profile, self.run_cfg = load_config(a.config, a.profile)
        self.client = VLMClient(self.profile, cache_dir=os.path.join(HERE, "vlm_cache"),
                                replay_only=a.replay)
        self.rotate_on = bool(self.run_cfg.get("allow_rotate", False))
        self.actions = {k: v for k, v in ACTIONS.items() if self.rotate_on or k != "rotate"}
        self.demos = self.load_demos(a)
        for k, need in (("push", "push"), ("mark_rub", "rub"), ("rub", "rub"), ("mark_place", "place"),
                        ("side_above", "sidepick"), ("side_centre", "sidepick"),
                        ("sidepick", "sidepick"), ("side_place", "sidepick"),
                        ("large_above", "largepick"), ("large_centre", "largepick"),
                        ("largepick", "largepick")) + tuple((k, "fold") for k in FO.ACTIONS) + tuple(
                        (k, "opendoor") for k in OD.ACTIONS):
            if not self.demos.get(need):
                self.actions.pop(k, None)
        self.tr = Translator(offline=a.no_robot)
        long = [d.get("distance_cm", 0.0) for d in self.demos.get("pick", {}).values()]
        if long and max(long) / 100 + 0.04 > self.tr.s["grasp_seek_max"]:   # a pick taught from far back
            self.tr.s["grasp_seek_max"] = max(long) / 100 + 0.04
        self.table_z = table_height(self.tr)
        self.last_state = None                 # (joints, gripper) from the translator's last read
        real_joints = self.tr.joints

        def joints():
            q, g = real_joints()
            self.last_state = (np.array(q, float), float(g))
            return q, g
        self.tr.joints = joints
        self.clip = MotionClip(self)
        self.shifts = PictureShifts()
        self.transition = None                 # (action, [3 frames]) of the last action
        self.prompts = {k: open(os.path.join(HERE, "prompts", f"{k}.md")).read()
                        for k in ("survey", "step")}
        self.scene = None                  # the latest survey answer
        self.history = []                  # (action text, result text) of earlier steps
        self.n_pick = self.n_place = self.n_survey = self.n_review = 0
        self.held = False                 # True only after a grasp that held, until let go
        self.hold_unverified = False      # a grasp closed the jaws: the model must say from the
                                          # picture whether the object is in them ("holding")
        self.refusals = []                # the last refused (action, reason) pairs, in order
        self.moved_objects = False        # has an action of ours moved an object since the last survey?
        self.need_check = False           # after drop: a centring move or look is needed before release
        self.since_survey = []            # what happened since the last survey (for a review)
        self.survey_parts = None          # the last survey's pictures and labels
        self.step_no = 0
        self.t0 = time.time()

        root = os.path.join(HERE, "runs")
        os.makedirs(root, exist_ok=True)
        n = 0
        while os.path.exists(os.path.join(root, f"run_{n:03d}")):
            n += 1
        self.dir = os.path.join(root, f"run_{n:03d}")
        os.makedirs(self.dir)
        self.log = open(os.path.join(self.dir, "log.jsonl"), "w")
        self.example_text, self.example_images = self.load_example(a.example)
        self.pick_sequence = self.load_pick_sequence(a.example) if a.example else []
        self.send_sequence = bool(self.pick_sequence)    # in the first step
        # demos (teach_demo.py): what each object looks like just before an action
        self.focus = None                 # (action, object) being worked on
        self.drop_spot = self.rub_spot = self.place_spot = None
        self.notes = ""                   # the model's own notes ("notes" in its replies)
        self.side = SP.SidePick(self)     # the side pick's actions (actions_sidepick.py)
        self.large = LP.LargePick(self)   # the large pick's actions (actions_largepick.py)
        self.folder = FO.Fold(self)       # the towel fold's actions (actions_fold.py)
        self.door = OD.OpenDoor(self)     # opening a door (actions_opendoor.py)
        self.counts = {}                  # successful actions, counted by the harness (log only)
        self.held_px = None
        self.spot_demo = {}
        if any(self.demos.get(k) for k in ("pick", "sidepick", "largepick", "fold", "opendoor")):
            self.example_images, self.pick_sequence, self.send_sequence = [], [], False
        for kind in ("pick", "sidepick", "largepick", "fold", "opendoor", "push", "drop", "place", "rub"):
            for name, d in self.demos.get(kind, {}).items():
                col, txt = DEMO_STYLE[kind]
                self.example_images.append((DEMO_LABEL[kind].format(name=f"{kind}_{name}", obj=name),
                                            draw_box(d["img"], d["box"], color=col, text=txt)))
                if kind == "place":
                    col, txt = DEMO_STYLE["held"]
                    self.example_images.append((f"Demo place_{name}: the held picture: where the object "
                                                "sits in the jaws for this place to work (MAGENTA box). After "
                                                "the grasp, outline the held object as held_px:",
                                                draw_box(d["held"], d["held_box"], color=col, text=txt)))
                if d.get("after") is not None and kind in ("pick", "sidepick", "largepick", "fold"):
                    self.example_images.append((f"Demo {kind}_{name}: just after the grasp ({name} held):",
                                                d["after"]))

    # .................................................................. logging
    def save_image(self, img, name):
        cv2.imwrite(os.path.join(self.dir, name), img)
        return name

    def save_request(self, kind, system, parts):
        """The request exactly as sent, as a web page: the system prompt, then each text
        and picture in order (pictures at the size the model gets). In requests/."""
        folder = os.path.join(self.dir, "requests")
        os.makedirs(folder, exist_ok=True)
        name = f"{self.n_request:03d}_{kind}_step{self.step_no:03d}.html"
        width = self.profile.get("image_width", 512)
        n_img = sum(1 for p in parts if isinstance(p, tuple))
        out = [f"<html><head><meta charset='utf-8'><title>{name}</title><style>"
               "body{font-family:sans-serif;max-width:900px;margin:20px auto;line-height:1.4}"
               "pre{white-space:pre-wrap;background:#f4f4f4;padding:10px}"
               ".t{margin:14px 0 4px}img{border:1px solid #999;max-width:100%}</style></head><body>",
               f"<h2>Request {self.n_request} ({kind}, step {self.step_no}): {n_img} pictures</h2>",
               "<details><summary>System prompt</summary><pre>" + html.escape(system) + "</pre></details>"]
        i = 0
        for p in parts:
            if isinstance(p, tuple):
                i += 1
                b64 = image_jpeg_b64(p[1], width)
                out.append(f"<div>picture {i} of {n_img}</div><img src='data:image/jpeg;base64,{b64}'>")
            else:
                out.append("<div class='t'><pre>" + html.escape(str(p)) + "</pre></div>")
        with open(os.path.join(folder, name), "w") as f:
            f.write("\n".join(out))
        return os.path.join("requests", name)

    def add_reply(self, page, reply):
        with open(os.path.join(self.dir, page), "a") as f:
            f.write("<h3>Reply</h3><pre>" + html.escape(str(reply)) + "</pre></body></html>")

    def write_log(self, **row):
        row["t_s"] = round(time.time() - self.t0, 1)
        self.log.write(json.dumps(row) + "\n")
        self.log.flush()

    def ask(self, kind, system, parts):
        """Ask the model; returns the parsed JSON (up to three attempts)."""
        if self.client.calls + self.client.cached >= self.run_cfg.get("max_calls", 80):
            raise VLMError(f"call limit reached ({self.run_cfg.get('max_calls', 80)} per job)")

        images = [p for p in parts if isinstance(p, tuple)]
        if kind == "step":
            images = images[-2:]  # previous + current (the example pictures repeat)

        names = [
            self.save_image(
                p[1] if not isinstance(p[1], str) else cv2.imread(p[1]),
                f"{kind}_{self.step_no:03d}_img{i}.jpg",
            )
            for i, p in enumerate(images)
        ]
        text_parts = [p for p in parts if not isinstance(p, tuple)]
        self.n_request = getattr(self, "n_request", 0) + 1
        page = self.save_request(kind, system, parts)
        t = time.time()

        for attempt in range(3):
            reply = self.client.ask(system, parts)
            try:
                out = parse_json_reply(reply)
                break
            except ValueError as e:
                self.write_log(
                    kind=kind + "_bad_reply",
                    step=self.step_no,
                    reply=reply,
                    finish=getattr(self.client, "last_finish", None),
                )
                if attempt == 2:
                    hint = (
                        " The model ran out of tokens before answering (finish_reason 'length'): "
                        "raise max_tokens in vlm_config.json or lower reasoning_effort."
                        if getattr(self.client, "last_finish", None) == "length"
                        else ""
                    )
                    raise VLMError(
                        f"the model gave no JSON answer after three attempts for the {kind} "
                        f"(its replies are in {self.dir}/log.jsonl).{hint}"
                    )
                parts = parts + [
                    f"Your reply was not one JSON object ({e}). Think briefly and reply "
                    "with only the JSON object."
                ]

        self.add_reply(page, reply)
        self.write_log(
            kind=kind,
            step=self.step_no,
            model=self.profile["model"],
            seconds=round(time.time() - t, 1),
            images=names,
            request_page=page,
            request_text=text_parts,
            reply=reply,
        )
        return out



    def ask_old(self, kind, system, parts):
        """Ask the model; returns the parsed JSON (one retry if the reply is not JSON)."""
        if self.client.calls + self.client.cached >= self.run_cfg.get("max_calls", 80):
            raise VLMError(f"call limit reached ({self.run_cfg.get('max_calls', 80)} per job)")
        images = [p for p in parts if isinstance(p, tuple)]
        if kind == "step":
            images = images[-2:]          # previous + current (the example pictures repeat)
        names = [self.save_image(p[1] if not isinstance(p[1], str) else cv2.imread(p[1]),
                                 f"{kind}_{self.step_no:03d}_img{i}.jpg") for i, p in enumerate(images)]
        text_parts = [p for p in parts if not isinstance(p, tuple)]
        self.n_request = getattr(self, "n_request", 0) + 1
        page = self.save_request(kind, system, parts)
        t = time.time()
        reply = self.client.ask(system, parts)
        try:
            out = parse_json_reply(reply)
        except ValueError as e:
            self.write_log(kind=kind + "_bad_reply", step=self.step_no, reply=reply,
                           finish=getattr(self.client, "last_finish", None))
            parts = parts + [f"Your reply was not one JSON object ({e}). Think briefly and reply "
                             "with only the JSON object."]
            reply = self.client.ask(system, parts)
            try:
                out = parse_json_reply(reply)
            except ValueError:
                self.write_log(kind=kind + "_bad_reply", step=self.step_no, reply=reply,
                               finish=getattr(self.client, "last_finish", None))
                hint = (" The model ran out of tokens before answering (finish_reason 'length'): "
                        "raise max_tokens in vlm_config.json or lower reasoning_effort."
                        if getattr(self.client, "last_finish", None) == "length" else "")
                raise VLMError(f"the model gave no JSON answer twice for the {kind} "
                               f"(its replies are in {self.dir}/log.jsonl).{hint}")
        self.add_reply(page, reply)
        self.write_log(kind=kind, step=self.step_no, model=self.profile["model"],
                       seconds=round(time.time() - t, 1), images=names, request_page=page,
                       request_text=text_parts, reply=reply)
        return out

    # .................................................................. demos
    def load_demos(self, a):
        """Every demos/<action>_demo_<object>.json (teach_demo.py), with its pictures; also
        the older drop_demo.json (teach_drop.py) as drop_bin."""
        out = {"pick": {}, "sidepick": {}, "largepick": {}, "fold": {}, "opendoor": {}, "push": {}, "drop": {}, "place": {},
               "rub": {}}
        files = sorted(glob.glob(os.path.join(HERE, "demos", "*_demo_*.json")))
        if os.path.exists(os.path.join(HERE, "drop_demo.json")):
            files.append(os.path.join(HERE, "drop_demo.json"))
        for f in files:
            base = os.path.basename(f)[:-5]
            kind, _, name = base.partition("_demo_")
            if base == "drop_demo":
                kind, name = "drop", "bin"
                if "bin" in out["drop"]:
                    continue
            if kind not in out or (kind == "drop" and getattr(a, "no_drop", False)):
                continue
            d = json.load(open(f))
            if not d.get("box"):
                print(f"{base}: no box drawn yet (teach_demo.py --box-only); not used.")
                continue
            d["img"] = cv2.imread(f[:-5] + ".jpg")
            d["after"] = cv2.imread(f[:-5] + "_after.jpg") if os.path.exists(f[:-5] + "_after.jpg") else None
            if d["img"] is None:
                print(f"{base}: its picture is missing; not used.")
                continue
            if kind == "sidepick" and d.get("above_cm") is None:
                print(f"{base}: taught the old way (from the side); teach it again with "
                      f"teach_demo.py --action sidepick --object {name}; not used.")
                continue
            if kind == "place":
                d["held"] = cv2.imread(f[:-5] + "_held.jpg")
                if d.get("release_cm") is None:
                    print(f"{base}: taught the old way (arm held by hand); teach it again with "
                          "teach_demo.py --action place; not used.")
                    continue
                if d["held"] is None or not d.get("held_box") or not d.get("size_cm"):
                    print(f"{base}: needs its held picture, held box and size "
                          "(teach_demo.py --action place); not used.")
                    continue
            out[kind][name] = d
        n = sum(len(v) for v in out.values())
        if n:
            print("Demos: " + ", ".join(f"{k}_{nm}" for k, v in out.items() for nm in v))
        return out

    def focus_demo(self):
        return self.demos.get(self.focus[0], {}).get(self.focus[1]) if self.focus else None

    def mark_demo(self):
        """The drop or rub demo being lined up (its spot not marked yet, nothing held)."""
        if self.held or not self.focus or self.focus[0] not in MARK_KINDS:
            return None
        if getattr(self, self.focus[0] + "_spot", None):
            return None
        return self.focus_demo()

    def act_demo(self, kinds=("pick", "push", "sidepick", "largepick", "fold", "opendoor")):
        """The pick or push demo being lined up."""
        if self.focus and self.focus[0] in kinds:
            return self.focus_demo()
        return None

    def uses(self, kind, name=None):
        """Whether the task uses a demo kind (or that demo): the model's "demos" list from the
        survey (or a later reply); without one, every loaded demo counts."""
        td = getattr(self, "task_demos", None)
        if td is None:
            return bool(self.demos.get(kind)) if name is None else name in self.demos.get(kind, {})
        if name is not None:
            return f"{kind}_{name}" in td
        return any(f"{kind}_{n}" in td for n in self.demos.get(kind, {}))

    def used_demo(self, kind):
        """The first demo of this kind the task uses, or None."""
        for n in self.demos.get(kind, {}):
            if self.uses(kind, n):
                return n
        return None

    def set_task_demos(self, names):
        """The model's choice of demos for this job (a list of "<action>_<object>")."""
        if not isinstance(names, list):
            return
        known = {f"{k}_{n}" for k, v in self.demos.items() for n in v}
        self.task_demos = {str(x) for x in names if str(x) in known}

    def default_focus(self):
        """Without a "demo" from the model: an unmarked drop or rub demo first (they must
        be marked before picking), else the only pick demo."""
        if self.focus or self.held:
            return
        for kind in MARK_KINDS:
            n = self.used_demo(kind)
            if n and not getattr(self, kind + "_spot", None):
                self.focus = (kind, n)
                return
        for kind in ("sidepick", "largepick", "fold", "opendoor", "pick"):
            used = [n for n in self.demos.get(kind, {}) if self.uses(kind, n)]
            if len(used) == 1 and (getattr(self, "task_demos", None) is not None or kind == "pick"):
                self.focus = (kind, used[0])
                return

    def set_focus(self, name):
        """The model's "demo": "<action>_<object>". Returns an error text or ""."""
        kind, _, obj = str(name).partition("_")
        if obj in self.demos.get(kind, {}):
            self.focus = (kind, obj)
            return ""
        names = [f"{k}_{n}" for k, v in self.demos.items() for n in v]
        return f'there is no demo "{name}" (demos: {", ".join(names) or "none"})'

    def near_cm(self):
        m = self.marking_place()
        if m:
            return m.get("distance_cm", 4.0)         # mark at the demo's distance or closer
        d = self.act_demo()
        if d:
            return d.get("distance_cm", 3.0) + 0.5
        return self.run_cfg.get("grasp_near_cm", 3.0)

    def action_depth(self):
        """How far the current action's end point is ahead along the gripper: the press depth
        for a push demo, grasp height otherwise."""
        d = self.act_demo(("push",))
        if d:
            return PU.push_cm(d) / 100, True       # a push goes the demo's distance
        m = self.marking_place()
        if m:
            return self.tr.depth_to(m["release_cm"] / 100)
        if self.act_demo(("sidepick", "largepick", "fold", "opendoor")):
            return 0.0, False                      # its own maneuver
        return self.tr.grasp_depth()

    def hold_limit(self):
        """A gripper reading above this means something is held."""
        lim = self.tr.s["gripper_closed"] + self.tr.s["hold_threshold"]
        d = self.act_demo(("pick", "sidepick", "largepick"))
        if d and d.get("held_reading") is not None:
            lim = min(lim, (self.tr.s["gripper_closed"] + d["held_reading"]) / 2)
        return lim

    def mark_z(self, x, y):
        """The height the gripper holds while lining up a drop or rub spot: the demo's."""
        return self.table_z + self.mark_demo()["up_cm"] / 100

    def mark_pose_off(self):
        """While lining up a drop or rub spot: (cm above the demo's height, deg off its tilt)
        of the gripper now, or None when not lining one up."""
        md = self.mark_demo()
        if not self.level_phase() or not md:
            return None
        z = self.tr.where()["xyz"][2]
        return (z - self.mark_z(0, 0)) * 100, self.tr.signed_tilt() - float(md["tilt_deg"])

    def at_mark_pose(self, dz_cm=2.0, dt_deg=10.0):
        """Is the gripper near enough the drop or rub demo's height and tilt for its picture
        to be comparable with the demo's (and for a mark made here to work)?"""
        off = self.mark_pose_off()
        return off is None or (abs(off[0]) <= dz_cm and abs(off[1]) <= dt_deg)

    def held_demo(self):
        """The place demo whose spot is marked, while something is held (its held box is
        then drawn on the current picture)."""
        if self.held and self.place_spot and self.spot_demo.get("place"):
            return self.demos["place"][self.spot_demo["place"]]
        return None

    def demo_box_style(self):
        if self.held_demo():
            return DEMO_STYLE["held"]
        m = self.mark_demo()
        if m:
            return DEMO_STYLE[self.focus[0]]
        if self.focus:
            return DEMO_STYLE[self.focus[0]]
        return DEMO_STYLE["pick"]

    # .................................................................. the example
    def load_example(self, folder):
        """A recorded demo (record_demos.py) as a worked example: its key pictures and
        the actions it took, written in this agent's action names."""
        if not folder:
            return "", []
        steps = json.load(open(os.path.join(folder, "steps.json")))
        acts = []                         # (action, args) in this agent's names
        for s in steps:
            c, v = s["call"], s.get("args", [])
            if c == "move_to" and len(v) == 3:
                a_, r_, u_ = cyl(np.array(v) / 100, self.table_z)
                acts.append(("move_to", {"angle_deg": a_, "out_cm": r_, "up_cm": u_}))
            elif c == "pick":
                acts.append(("grasp", {}))
            elif c == "put_down" and acts and acts[-1][0] == "move_to":
                m = acts.pop()[1]         # the demo moved above the spot, then put it down
                acts.append(("place", {"angle_deg": m["angle_deg"], "out_cm": m["out_cm"]}))
        lines = [json.dumps({"action": k, "args": v}) for k, v in acts]
        box = self.run_cfg["target_box"]
        imgs = []
        for key, label in (("key_1_before_pick.jpg", "Example picture just before the jaws closed (the object is in the green box, at the size to aim for):"),
                           ("key_2_after_pick.jpg", "Example picture just after a successful grasp (the object is held):")):
            p = os.path.join(folder, key)
            if os.path.exists(p):
                img = cv2.imread(p)
                imgs.append((label, draw_box(img, box) if key.startswith("key_1") else img))
        imgs += self.motion_example(folder, box)
        text = ("Example of a successful pick-and-place done earlier with this robot (one action per step):\n"
                + "\n".join(lines))
        return text, imgs

    def load_pick_sequence(self, folder, n=8):
        """n frames from the demo's pick, from above the cube with the jaws open down to just
        before the jaws start closing, each labelled with how high the jaw tips are."""
        try:
            rows = [json.loads(l) for l in open(os.path.join(folder, "states.jsonl"))]
        except OSError:
            return []
        pick = [r for r in rows if r.get("phase") == "pick" and "xyz_m" in r and "gripper" in r]
        if len(pick) < 3:
            return []
        g_open = max(r["gripper"] for r in pick)
        # up to the last frame before the jaws start closing
        end = 0
        for i, r in enumerate(pick):
            if r["gripper"] >= g_open - 5:
                end = i
            else:
                break
        seg = pick[:end + 1]
        if len(seg) < 2:
            return []
        idx = sorted(set(int(round(v)) for v in np.linspace(0, len(seg) - 1, n)))
        cap = cv2.VideoCapture(os.path.join(folder, "video.mp4"))
        out = []
        for j, i in enumerate(idx, 1):
            r = seg[i]
            cap.set(cv2.CAP_PROP_POS_FRAMES, r["frame"])
            ok, img = cap.read()
            if not ok:
                continue
            p = np.array(r["xyz_m"])
            f = self.tr.floor_z(p[0], p[1])
            above = f"{(p[2] - f) * 100:.1f} cm above the surface" if f is not None else ""
            what = ("above the cube, jaws open" if j == 1 else
                    "jaws around the cube, just before they close" if j == len(idx) else "on the way down")
            if j == len(idx):
                img = draw_box(img, self.run_cfg["target_box"])
                what += "; this is the picture to reproduce: the cube in the green box at this size"
            out.append((f"Successful pick from the demo, frame {j} of {len(idx)} ({what}): jaw tips {above}, "
                        f"gripper opening {r['gripper']:.0f}.", img))
        cap.release()
        return out

    def motion_example(self, folder, box):
        """Two frames from the demo's approach to the cube, a few cm apart at about the
        same height, labelled with the gripper move between them: shows how the picture
        shifts when the gripper moves."""
        try:
            rows = [json.loads(l) for l in open(os.path.join(folder, "states.jsonl"))]
        except OSError:
            return []
        app = [r for r in rows if r.get("phase") == "approach" and "xyz_m" in r]
        if len(app) < 2:
            return []
        b = app[-1]
        pb = np.array(b["xyz_m"])
        a = None
        for r in reversed(app[:-1]):
            pa = np.array(r["xyz_m"])
            if abs(pa[2] - pb[2]) < 0.015 and 0.025 <= np.linalg.norm((pb - pa)[:2]) <= 0.06:
                a = r
                break
        if a is None:
            return []
        cap = cv2.VideoCapture(os.path.join(folder, "video.mp4"))
        pics = []
        for r in (a, b):
            cap.set(cv2.CAP_PROP_POS_FRAMES, r["frame"])
            ok, img = cap.read()
            if not ok:
                cap.release()
                return []
            pics.append(draw_box(img, box, label=False))
        cap.release()
        pa = np.array(a["xyz_m"])
        t, o, u = cyl_delta(pa, pb)
        return [(f"Example of how the picture moves (from the same demo): picture A, gripper at "
                 f"{cyl_text(pa, self.table_z)}:", pics[0]),
                (f"Picture B, after the gripper turned {t:+.1f} deg, moved out {o:+.1f} cm and up {u:+.1f} cm "
                 "(to above the cube). Note which way the table and the cube shifted in the picture.", pics[1])]

    # .................................................................. survey
    def survey(self):
        """Replay the saved sweep (or reuse the newest one with --no-robot), pick some
        pictures, ask the model where things are."""
        if self.a.no_robot:
            sweeps = sorted(d for d in glob.glob(os.path.join(HERE, "surveys", "sweep_[0-9]*"))
                            if os.path.exists(os.path.join(d, "states.jsonl")))
            if not sweeps:
                raise VLMError("no sweep in surveys/; run sweep.py once with the robot")
            folder = sweeps[-1]
        else:
            folder = self.replay_sweep()
        self.n_survey += 1
        frames = self.pick_frames(folder, self.run_cfg["survey_frames"])
        parts = []
        self.survey_poses = [(xyz, q) for _, xyz, tilt, q in frames]
        for i, (img, xyz, tilt, _) in enumerate(frames, 1):
            parts.append(f"Picture {i}: gripper at {cyl_text(np.array(xyz) / 100, self.table_z)}, "
                         f"tilted {tilt:.0f} degrees from straight down.")
            parts.append(("image", img))
        self.survey_parts = parts
        system = self.prompts["survey"].format(task=self.a.task, table_z_cm=cm(self.table_z),
                                              reach_cm=round(self.tr.s["max_reach"] * 100),
                                              raised=raised_text(self.tr, self.table_z))
        names = [f"{k}_{n}" for k, v in self.demos.items() for n in v]
        if names:
            system += ("\n\nTaught demos available (\"<action>_<object>\"): " + ", ".join(names) + ". "
                       "Add \"demos\": [...] to your reply: ONLY the ones this job needs, from the task "
                       "(e.g. a side pick of the pepper: [\"sidepick_pepper\"]; stacking blocks: "
                       "[\"pick_cube\", \"place_cube\"]; into the bin: [\"pick_cube\", \"drop_bin\"]). "
                       "Drop, place and rub demos in it must be marked before anything is picked; "
                       "the others are ignored.")
        if self.demos.get("fold"):
            system += FO.SURVEY
        if self.demos.get("opendoor"):
            system += OD.SURVEY
        self.scene = self.ask("survey", system, parts)
        self.set_task_demos(self.scene.get("demos"))
        print("Survey:", json.dumps(self.scene, indent=1))
        self.history.append(("survey", f"found: {self.scene_text()}"))
        self.moved_objects, self.since_survey = False, []
        self.at_seen = False                       # no picture until the arm is at a survey pose
        return Result(True, "survey done", self.tr.where()["xyz"])

    def first_seen_picture(self):
        """The survey picture to start from: the destination's (while a drop, place or rub spot
        still has to be marked), else the object to pick; its best picture. (k, name) or None."""
        objs = [o for o in (getattr(self, "scene", None) or {}).get("objects", []) if isinstance(o, dict)]
        n = len(getattr(self, "survey_poses", []) or [])
        mark = any(self.uses(k) and not getattr(self, k + "_spot", None) for k in MARK_KINDS)
        order = ("destination", "pick") if mark else ("pick", "destination")
        for role in order + (None,):
            for o in objs:
                if role is not None and o.get("role") != role:
                    continue
                for k in [o.get("best_picture")] + list(o.get("seen_in") or []):
                    try:
                        k = int(k)
                    except (TypeError, ValueError):
                        continue
                    if 1 <= k <= n:
                        return k, str(o.get("name", "it"))
        return None

    def review_survey(self):
        """No motion: the last survey's pictures again, with what was seen since, and a
        request for corrected positions."""
        if not self.survey_parts:
            return Result(False, "there is no survey to review yet", self.tr.where()["xyz"])
        self.n_review += 1
        since = "\n".join(self.since_survey[-12:]) or "(nothing yet)"
        parts = list(self.survey_parts) + [
            "This is a second look at the same survey pictures. Your earlier answer was: "
            + self.scene_text() + ".",
            "Since then, near those positions, this is what happened (each step: what you "
            "thought, what you did, the result):\n" + since,
            "The object was not where you estimated. Look at the pictures again, taking that "
            "into account, and give corrected positions (same JSON format as before)."]
        system = self.prompts["survey"].format(task=self.a.task, table_z_cm=cm(self.table_z),
                                              reach_cm=round(self.tr.s["max_reach"] * 100),
                                              raised=raised_text(self.tr, self.table_z))
        self.scene = self.ask("review", system, parts)
        print("Survey review:", json.dumps(self.scene, indent=1))
        return Result(True, f"survey reviewed; now: {self.scene_text()}", self.tr.where()["xyz"])

    def replay_saved_sweep_check(self, saved):
        st = os.stat(self.tr.s["model"])
        k = saved["key"]
        same_model = k["model"][1:] == [st.st_size, int(st.st_mtime)]
        ranges = {j: [round(v, 1) for v in r] for j, r in sorted(self.tr.ranges.items())}
        return same_model and k["ranges"] == ranges

    def replay_sweep(self):
        import sweep
        from record_demos import Recorder
        plan_file = os.path.join(HERE, "surveys", sweep.PLAN_FILE)
        if not os.path.exists(plan_file):
            raise VLMError("no saved sweep plan; run python3 sweep.py once first")
        saved = json.load(open(plan_file))
        if not self.replay_saved_sweep_check(saved):
            raise VLMError("the saved sweep plan is out of date (workspace or servo limits "
                           "changed); run python3 sweep.py once again")
        sweep_speed = self.run_cfg.get("sweep_speed_cm_s", 6.0) / 100   # recorded at 4; faster = more blur
        print(f"Survey: replaying the saved sweep at {sweep_speed*100:.0f} cm/s ...")
        t0 = time.time()
        r = self.tr.move_to(*saved["start_xyz"])
        if not r.ok:
            raise VLMError(f"cannot get to the start of the sweep: {r}")
        out = os.path.join(HERE, "surveys")
        n = 0
        while os.path.exists(os.path.join(out, f"sweep_{n:03d}")):
            n += 1
        folder = os.path.join(out, f"sweep_{n:03d}")
        os.makedirs(folder)
        rec = Recorder(self.tr, self.cam) if not hasattr(self, "rec") else self.rec
        self.rec = rec
        rec.start(folder)
        plan, labels = np.array(saved["plan"]), saved["labels"]
        for lab in dict.fromkeys(labels):
            rec.phase = lab
            part = plan[[l == lab for l in labels]]
            why = self.tr._execute(part, speed=sweep_speed, settle=False)
            if why:
                print(f"  sweep stopped in {lab}: {why}")
                break
        rec.phase = "end"
        rec.stop()
        print(f"  sweep took {time.time() - t0:.0f} s")
        self.back_to_start()
        return folder

    def back_to_start(self):
        """After the sweep the gripper may be tipped up (last ring) and far out or to the side;
        from there every normal move needs a sudden wrist swing and is refused. Go back, with
        checked joint moves (every point inside the safe area), to 8 cm above the ready pose,
        pointing down; if that is not possible, point down where it is. If neither can be
        planned from there: first pull the jaw tips in to 24 cm out (same height), or go straight
        up 6 cm, or both, and try again from there."""
        tr = self.tr
        ready = tr.fk(np.array(tr.ready_q, float))[:3, 3]
        whys = []

        def joint_to(p, seed=None):
            """One checked joint move to jaw tips at p. '' done, None not plannable, else why it stopped."""
            q_now, _ = tr.joints()            # plan from where the arm really is, every time
            q_to, why = tr.ik(q_now if seed is None else seed, np.array(p, float))
            if q_to is None:
                whys.append(f"to {', '.join(f'{cm(v)}' for v in p)} cm: {why}")
                return None
            seg, why = tr.joint_path(q_now, q_to)  # checked; from a start already a little too
                                                   #   low it may pass points that are not worse
            if seg is None:
                whys.append(f"to {', '.join(f'{cm(v)}' for v in p)} cm: {why}")
                return None
            return tr._execute(np.array(seg), speed=0.04)

        def finish():
            x, y, z = tr.where()["xyz"]
            for p, seed in (((ready[0], ready[1], ready[2] + 0.08), np.array(tr.ready_q, float)),
                            ((x, y, z), None)):
                res = joint_to(p, seed)
                if res is None:
                    continue                   # not plannable: try the next way back
                print(f"  back to a normal pose: {'done' if not res else res}  (now at "
                      f"{', '.join(f'{cm(v)}' for v in tr.where()['xyz'])} cm)")
                if not res:
                    return True
                # it moved and stopped: do not try again from here; hold and stop the run
                raise VLMError("stopped on the way back from the end of the sweep; holding where it "
                               "is (check the arm, then move it by hand or restart)")
            return False

        if finish():
            return
        x, y, z = tr.where()["xyz"]
        r = math.hypot(x, y)
        k = min(1.0, 0.24 / r) if r > 1e-6 else 1.0
        for name, p in (("pulling in to 24 cm out", (x * k, y * k, z)),
                        ("going straight up 6 cm", (x, y, z + 0.06)),
                        ("pulling in and up", (x * k, y * k, z + 0.06))):
            if name.startswith("pulling") and k >= 0.99:
                continue
            res = joint_to(p)
            if res is None:
                continue
            print(f"  {name} first: {'done' if not res else res}  (now at "
                  f"{', '.join(f'{cm(v)}' for v in tr.where()['xyz'])} cm)")
            if res:
                raise VLMError(f"stopped while {name} after the sweep; holding where it is (check "
                               "the arm, then move it by hand or restart)")
            if finish():
                return
            x, y, z = tr.where()["xyz"]        # try the rest from here
            r = math.hypot(x, y)
            k = min(1.0, 0.24 / r) if r > 1e-6 else 1.0
        raise VLMError("cannot bring the arm back from the end of the sweep: " + "; ".join(whys[-4:]))

    def pick_frames(self, folder, n):
        """n frames spread evenly along the camera's path (by distance travelled)."""
        rows = [json.loads(l) for l in open(os.path.join(folder, "states.jsonl"))]
        rows = [r for r in rows if "xyz_m" in r]
        if not rows:
            raise VLMError(f"no positions in {folder}/states.jsonl")
        pos = np.array([r["xyz_m"] for r in rows])
        dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))]
        targets = np.linspace(0, dist[-1], n)
        idx = sorted(set(int(np.argmin(np.abs(dist - t))) for t in targets))
        cap = cv2.VideoCapture(os.path.join(folder, "video.mp4"))
        out = []
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, rows[i]["frame"])
            ok, img = cap.read()
            if not ok:
                continue
            q = np.array([rows[i]["joints_deg"][j] for j in ARM])
            out.append((img, [cm(v) for v in rows[i]["xyz_m"]], camera_tilt_deg(self.tr, q), q))
        cap.release()
        return out

    def best_picture(self, o):
        """The survey picture to go back to for object o (its best_picture, else the first
        picture it was seen in), or None."""
        n = len(getattr(self, "survey_poses", []) or [])
        for k in [o.get("best_picture")] + list(o.get("seen_in") or []):
            try:
                k = int(k)
            except (TypeError, ValueError):
                continue
            if 1 <= k <= n:
                return k
        return None

    def seen_for_now(self):
        """(name, picture) of a survey object the current phase works on (a destination while
        lining up a drop or rub place, else an object to pick) that a survey picture shows."""
        if not self.scene:
            return None
        want = ("destination",) if self.bin_phase() else ("pick",)
        for o in self.scene.get("objects", []):
            if o.get("role") in want and self.best_picture(o):
                return o.get("name"), self.best_picture(o)
        return None

    def scene_text(self):
        if not self.scene:
            return "(no survey yet)"
        objs = self.scene.get("objects", [])
        s = "; ".join(f"{o.get('name')} ({o.get('role')}) at angle {o.get('angle_deg')} deg, "
                      f"{o.get('out_cm')} cm out [{o.get('confidence')}]"
                      + (f", best seen in survey picture {self.best_picture(o)}"
                         if self.best_picture(o) else "") for o in objs)
        return s or "nothing found"

    # .................................................................. one step
    def state_text(self):
        w = self.tr.where()
        x, y, z = (cm(v) for v in w["xyz"])
        g = w["gripper"]
        jaws = ("holding something" if self.held else
                "open" if self.jaws_open(g) else
                "closed (empty)")
        above = w["height_above_floor_m"]
        t = self.tr.tilt_deg()
        return (f"Now: gripper at {cyl_text(w['xyz'], self.table_z)}, "
                + ("pointing straight down" if t <= self.tr.s["tilt_tol_deg"] else
                   f"tilted {t:.0f} deg from straight down"
                   + (", toward the base" if self.tr.signed_tilt() < 0 else ", outward"))
                + (f" (the recorded surface right here is at {round((w['xyz'][2] - above - self.table_z) * 100, 1)} cm up)"
                   if above is not None and abs(w['xyz'][2] - above - self.table_z) > 0.015 else "")
                + f"; jaws {jaws} (gripper reading {g})"
                + (f", turned {self.tr.roll_offset():+.0f} deg from their usual angle"
                   if abs(self.tr.roll_offset()) >= 0.5 else "") + "."
                + self.spots_text()
                + self.pick_height_text()
                + (f"\nYour notes (from your earlier replies; kept until you write new ones): "
                   f"{self.notes}" if getattr(self, "notes", "") else ""))

    def spots_text(self):
        t = ""
        for kind in MARK_KINDS:
            spot = getattr(self, kind + "_spot", None)
            if spot:
                t += f" Marked {kind} spot ({self.spot_demo.get(kind, '')}): " + cyl_text(spot[:3], self.table_z) + "."
            elif self.uses(kind):
                t += f" No {kind} spot marked yet."
        if not any(self.demos.get(k) for k in MARK_KINDS) and not getattr(self, "drop_spot", None):
            t += " No drop spot marked yet."
        if self.folder.corner is not None:
            t += f" Marked place to land on: {self.folder.where_text()}."
        if self.focus:
            m = self.mark_demo()
            t += (f" Working on demo {self.focus[0]}_{self.focus[1]}"
                  + (": line its place up with the box at the demo's height, then mark it." if m else "."))
        return t

    def short_move_text(self, p0, asked_cm):
        """If a nudge moved the gripper much less than asked (the arm near the end of its
        range): say so, so the same move is not asked again and again."""
        moved = float(np.linalg.norm(np.array(self.tr.where()["xyz"]) - p0)) * 100
        if asked_cm >= 0.3 and moved < 0.5 * asked_cm:
            return (f"; BUT it moved only {moved:.1f} of {asked_cm:.1f} cm: the arm is near the end of "
                    "its range here, so asking again will not help: approach (forward or back), "
                    "or come from another position")
        return ""

    def retilt_if_nearer(self):
        """After moves that keep the wrist angle: once the gripper is more than 5 cm nearer the
        base or further out than where that angle was chosen (e.g. after go_seen, whose angle
        suits the survey pose, not the object), choose it again (as close to straight down
        as works here)."""
        tr = self.tr
        r_now = math.hypot(*tr.where()["xyz"][:2])
        z_now = tr.where()["xyz"][2]
        r_chosen = getattr(self, "tilt_r", None)
        z_chosen = getattr(self, "tilt_z", None)
        if r_chosen is None:
            return ""
        lower = z_chosen is not None and z_now < z_chosen - 0.05
        if abs(r_now - r_chosen) <= 0.05 and not lower:
            return ""
        way = ("lower" if lower and abs(r_now - r_chosen) <= 0.05 else
               "nearer the base" if r_now < r_chosen else "further out")
        self.tilt_r = r_now
        self.tilt_z = z_now
        t, q_t = tr.auto_tilt()
        if t is None or abs(t - tr.signed_tilt()) <= 5:
            return ""
        o = tr.orient(t, q_end=q_t)
        if o.ok:
            self.seen_tilt = False
        return (f"wrist angle chosen again, {way} now: {abs(t)} deg from straight down "
                "(the picture changes: centre again)") if o.ok else ""

    def retilt_here(self):
        """After go_seen, once the object is centred: choose the wrist angle for this spot
        (as close to straight down as works here) instead of the survey picture's.
        Returns a Result if the angle changed (the picture then changes), else None."""
        tr = self.tr
        self.seen_tilt = False
        self.tilt_r = math.hypot(*tr.where()["xyz"][:2]); self.tilt_z = tr.where()["xyz"][2]
        t, q_t = tr.auto_tilt()
        if t is None or abs(t - tr.signed_tilt()) <= 5:
            return None
        o = tr.orient(t, q_end=q_t)
        if not o.ok:
            return None
        return Result(True, f"the object was centred; the wrist angle is now chosen for this spot "
                      f"instead of the survey picture's: {abs(t)} deg from straight down"
                      + (", tipped back toward the base" if t < 0 else "")
                      + ". The picture changed: centre again (nothing else was done)",
                      tr.where()["xyz"])

    def level_phase(self):
        """Lining up a drop or rub place: the gripper is held level at the demo's height.
        (A place demo is lined up like a pick: centre and approach.)"""
        return self.bin_phase() and self.focus[0] in ("drop", "rub")

    def tilt_demo(self):
        """The demo whose tilt the gripper keeps while lining up: an unmarked place demo, or
        a side-pick demo (nothing held)."""
        if self.held:
            return None
        return self.marking_place()

    def hold_place_tilt(self):
        """While lining up a place target: point the gripper as in the place demo (its saved
        tilt), or as near to it as works here, so the place is made the way it was taught.
        Returns a note, or ""."""
        mp = self.tilt_demo()
        if not mp or mp.get("tilt_deg") is None:
            return ""
        tr = self.tr
        want = float(mp["tilt_deg"])
        if abs(tr.signed_tilt() - want) <= 3:
            return ""
        first_why = ""
        for d in (0, 5, -5, 10, -10, 15, -15, 20, -20):
            t = max(-45.0, min(90.0, want + d))
            o = tr.orient(t)
            if not o.ok and not first_why:
                first_why = o.reason
            if o.ok:
                got = tr.signed_tilt()
                self.tilt_r = math.hypot(*tr.where()["xyz"][:2]); self.tilt_z = tr.where()["xyz"][2]
                if abs(got - want) <= 3:
                    return f"gripper set to the demo's tilt ({want:.0f} deg from straight down)"
                return (f"gripper set to {got:.0f} deg from straight down, the nearest to the "
                        f"demo's {want:.0f} deg that works here")
        return (f"cannot point the gripper near the demo's tilt ({want:.0f} deg) here ({first_why}): "
                f"go_seen the target's survey picture again (it moves to the place demo's pose), "
                f"or try a spot nearer or further from the base")

    def retry_place_tilt(self):
        """While lining up a place target or a side pick, after a move: if the gripper is still
        more than 3 deg off the demo's tilt (e.g. set at a high survey pose, where that tilt
        cannot be reached), turn toward it, at most 10 deg per step, ABOUT THE TARGET: the
        point ahead along the gripper (the release point, or the side pick's closing point) is
        kept where it is and the arm swings around it, so the camera keeps looking at the
        object. Not right after the model chose a tilt itself (move_to with tilt_deg).
        Returns a note, or "" (nothing changed)."""
        mp = self.tilt_demo()
        if self.held or not mp or mp.get("tilt_deg") is None:
            return ""
        if getattr(self, "explicit_tilt_step", -9) >= self.step_no - 1:
            return ""
        tr = self.tr
        want, cur = float(mp["tilt_deg"]), tr.signed_tilt()
        if abs(cur - want) <= 3:
            return ""
        q = tr.joints()[0]
        p = tr.fk(q)[:3, 3].copy()
        k, ax = tr._axis(q)
        if self.marking_place():
            dep, reached = tr.depth_to(mp["release_cm"] / 100)
            dep = dep if reached and dep > 0.01 else 0.10
        else:
            dep = mp.get("distance_cm", 4.0) / 100
        P = p + ax * dep                                  # the aimed-at point, kept fixed
        step = self.run_cfg.get("tilt_step_deg", 10.0)
        for size in (step, step / 2):
            t = cur + max(-size, min(size, want - cur))
            k2, a2 = tr.tipped_axis(P[0], P[1], t)
            p2 = P - a2 * dep
            q2 = tr.solve_axis_any(q, p2, a2, k2)
            if q2 is None:
                continue
            plan, why = tr.joint_path(q, q2, pick=True)
            if plan is None:
                continue
            if tr._execute(np.array(plan), speed=0.02):
                continue
            got = tr.signed_tilt()
            self.tilt_r = math.hypot(*tr.where()["xyz"][:2]); self.tilt_z = tr.where()["xyz"][2]
            more = "" if abs(got - want) <= 3 else "; more steps follow as you line up"
            return (f"gripper now {got:.0f} deg from straight down (the demo: {want:.0f} deg; it was "
                    f"{cur:.0f}), turned about the object so it stays in view{more}: centre again")
        return ""

    def centre_tol(self):
        """How close to the box centre counts as centred (share of the box's size): tighter
        for a place target (place_center_tol), since every bit of it ends up in where the
        object lands."""
        if self.marking_place():
            return self.run_cfg.get("place_center_tol", 0.05)
        return self.run_cfg.get("centre_tol", 0.1)

    def place_pose(self, angle_deg, out_cm):
        """Lining up a place target: go to the place demo's own start pose, set at the
        survey's estimate of the target (angle_deg, out_cm): the demo's tilt, its distance
        back along the gripper from the release point, the release point the demo's height
        above the floor there. The arm takes the demo's forward posture in one checked joint
        move, so the demo's tilt stays reachable while centring. If that pose is out of
        reach, the estimate is moved in or out along the line from the base. "" or why not."""
        mp = self.marking_place()
        if not mp or mp.get("tilt_deg") is None or mp.get("release_cm") is None:
            return "the place demo has no saved pose"
        tr = self.tr
        t = float(mp["tilt_deg"])
        ahead = float(mp.get("distance_cm") or 3.0) / 100
        rel = float(mp["release_cm"]) / 100
        q0 = tr.joints()[0]
        why_last = "out of reach"
        for s_cm in (0, 2, -2, 4, -4, 6, -6):
            x, y, _ = from_cyl(angle_deg, out_cm + s_cm, 0, self.table_z)
            f = tr.floor_z(x, y)
            if f is None:
                why_last = "not in the recorded workspace"
                continue
            k, a = tr.tipped_axis(x, y, t)
            p = np.array([x, y, f + rel]) - np.asarray(a, float) * ahead
            q = tr.solve_axis_any(q0, p, a, k)
            if q is None:
                why_last = f"the arm cannot point {t:.0f} deg from straight down there"
                continue
            q[4] = q0[4]                               # keep the jaws' turn
            plan, why = tr.joint_path(q0, q)
            if plan is None:
                why_last = why
                continue
            w = tr._execute(np.array(plan), speed=0.02)
            if w:
                return f"stopped on the way to the place demo's pose: {w}"
            self.tilt_r = math.hypot(*tr.where()["xyz"][:2]); self.tilt_z = tr.where()["xyz"][2]
            return ""
        return (f"the place demo's pose (tilted {t:.0f} deg) is out of reach for a target at "
                f"angle {angle_deg:+.0f} deg, {out_cm:.0f} cm out, even moved up to 6 cm in or out "
                f"({why_last})")

    def marking_place(self):
        """The place demo being lined up (not marked yet, nothing held), or None."""
        m = self.mark_demo()
        return m if m and self.focus[0] == "place" else None

    def bin_phase(self):
        """Lining up a drop or rub demo's place (not marked yet, nothing held)."""
        return self.mark_demo() is not None

    def active_box(self):
        h = self.held_demo()
        if h:
            return h["held_box"]
        m = self.mark_demo() or self.act_demo()
        if m:
            return m["box"]
        return self.run_cfg["target_box"]

    def jaws_open(self, g=None):
        g = self.tr.joints()[1] if g is None else g
        return g >= self.tr.s["gripper_open"] - 5

    def pick_height_text(self):
        x, y, z = self.tr.where()["xyz"]
        f = self.tr.floor_z(x, y)
        if f is None:
            return ""
        t = f" The jaw tips are {round((z - f) * 100, 1)} cm above the recorded surface here"
        d, reached = self.action_depth()
        if reached:
            if self.act_demo(("push",)):
                t += f"; push goes {d*100:.1f} cm straight down from here (the demo's)"
            elif self.marking_place():
                mp = self.marking_place()
                closest = mp.get("distance_cm", 4.0) - self.run_cfg.get("place_closer_cm", 0.5)
                t += (f"; the release point (where the place demo lets go, on the target) is "
                      f"{d*100:.1f} cm ahead along the gripper (mark_place between {closest:.1f} and "
                      f"{mp.get('distance_cm', 4.0):.1f} cm)")
            else:
                t += (f"; grasp height (where the demo closed) is {d*100:.1f} cm ahead along the "
                      "gripper")
        return t + "."

    def approach_shift_text(self):
        """The measured picture shift per +1 cm of approach, if any."""
        v = self.shifts.samples.get("approach")
        if not v:
            return ""
        dx = sum(a for a, _, _ in v) / len(v)
        dy = sum(b for _, b, _ in v) / len(v)
        return (f" Measured so far: approach +1 cm moves the object {self.shifts.word(dx, 'right', 'left')}"
                f" and {self.shifts.word(dy, 'down', 'up')} in the picture; correct for that with centre.")

    def rotate_texts(self):
        """Prompt pieces that depend on whether turning the jaws is allowed."""
        rs = self.tr.s
        if not self.rotate_on:
            return dict(turned=TURNED_PLAIN, turn_field="", turn_json="", turn_leave="cube_px",
                        rotate_action="", rotate_step="", grasp_no="5")
        return dict(
            turned=TURNED_ROT,
            turn_field=(', and "cube_turn_deg": how far the object\'s edges are turned from\n'
                        "square to the picture's edges, + = turned clockwise in the picture, - = "
                        "counterclockwise\n(between -45 and +45; 0 = square, as in the demo)"),
            turn_json='"cube_turn_deg": 0, ', turn_leave="cube_px and cube_turn_deg",
            rotate_action=(f'- "rotate"   args {{"deg"}}: turn the jaws (the wrist) in place, at most '
                           f'{rs["roll_step_max"]:.0f} deg per step\n  and at most {rs["roll_max"]:.0f} deg '
                           "either way from their usual angle; the camera turns with them.\n  Only once "
                           "the object is centred on the green box (refused otherwise). Your first turn is\n"
                           "  a test: 5 to 10 deg; then the table tells you how much cube_turn_deg changes "
                           "per degree,\n  and which way the object shifts in the picture. Later moves keep "
                           "the jaw angle.\n"),
            rotate_step=('5. If the object is turned (cube_turn_deg not near 0): "rotate" until it is '
                         "square, then\n   nudge to re-centre.\n"),
            grasp_no="6")

    def step(self):
        self.step_no += 1
        self.default_focus()                       # which demo is lined up (before going anywhere)
        if not getattr(self, "at_seen", True) and not self.held:   # never a picture from the
            first = self.first_seen_picture()                     #   pose the survey ended in
            if first:
                k, name = first
                r = self.go_seen(k)
                print(f"[{self.step_no}] (by itself) go_seen {{'picture': {k}}} for {name}\n      -> "
                      f"{'done' if r.ok else 'REFUSED'}: {r.reason}")
                self.history.append(("go_seen", f"by itself, to survey picture {k} ({name}): "
                                     f"{'done' if r.ok else 'refused: ' + r.reason}"))
            self.at_seen = True
        self.default_focus()
        col, txt = self.demo_box_style()
        frame = draw_box(self.cam.fresh(), self.active_box(), color=col, text=txt)
        rc = self.run_cfg
        system = self.prompts["step"].format(
            task=self.a.task, example=self.example_text,
            box="[" + ", ".join(f"{v:.2f}" for v in rc["target_box"]) + "]",
            size_min=f"{rc.get('grasp_size_min', 0.7):.1f}", size_max=f"{rc.get('grasp_size_max', 1.5):.1f}",
            fine_turn=f"{rc.get('fine_turn_deg', 5.0):.0f}", fine_cm=f"{rc.get('fine_move_cm', 2.0):.0f}",
            push=f"{rc.get('grasp_push_cm', 1.0):.0f}",
            near=f"{self.near_cm():.1f}",
            **self.rotate_texts(),
            nudge_dirs=self.nudge_text(), drop_text=self.drop_text(),
            demo_actions=self.demo_actions_text())
        parts = []
        for label, img in self.example_images:
            parts += [label, ("image", img)]
        if self.send_sequence and self.pick_sequence:
            parts.append("How a successful pick looked from the wrist camera, step by step (from the "
                         "recorded demo):")
            for label, img in self.pick_sequence:
                parts += [label, ("image", img)]
            self.send_sequence = False
        recent = self.history
        #recent = self.history[-8:]
        parts.append("Objects from the survey: " + self.scene_text())
        parts.append("Raised areas in the recorded workspace (things recorded high, e.g. a container "
                     "or a stack; measured, not estimated): " + raised_text(self.tr, self.table_z))
        parts.append("Steps so far:\n" + ("\n".join(f"- {a} -> {r}" for a, r in recent) if recent else "(none)"))
        parts.append(f"Attempts used: grasp {self.n_pick}/{rc['max_pick_attempts']}, "
                     f"place {self.n_place}/{rc['max_place_attempts']}, "
                     f"survey {self.n_survey}/{rc.get('max_surveys', 2)}, "
                     f"survey review {self.n_review}/{rc.get('max_reviews', 3)}. "
                     + ("An action of yours has moved an object since the last survey, so a new "
                        "survey is allowed." if self.moved_objects else
                        "Nothing has been moved since the last survey, so a new survey is NOT "
                        "allowed (use look or review_survey)."))
        parts.append(self.state_text())
        here = np.array(self.tr.where()["xyz"])
        prev = getattr(self, "prev", None)
        trans = self.transition
        if trans and trans[1]:
            act_name, frames = trans
            parts.append(f"The last action ({act_name}) as it happened, from start to end:")
            for name, (img, st) in zip(("start", "middle", "end"), frames):
                lab = f"{name}"
                if st is not None:
                    q, g = st
                    lab += (f": gripper at {cyl_text(self.tr.fk(q)[:3, 3], self.table_z)}, "
                            f"tilted {self.tr.tilt_deg(q):.0f} deg, jaws opening {g:.0f}")
                parts += [lab, ("image", img)]
            if prev is not None:
                t, o, u = cyl_delta(prev[1], here)
                parts.append(f"In all, the gripper turned {t:+.1f} deg, moved out {o:+.1f} cm and up "
                             f"{u:+.1f} cm. Compare the pictures to see which way things shift in the "
                             "picture for a turn, for out and for up.")
            self.transition = None
        elif prev is not None and np.linalg.norm(here - prev[1]) > 0.005:
            t, o, u = cyl_delta(prev[1], here)
            parts.append(f"Previous wrist picture, taken at {cyl_text(prev[1], self.table_z)} "
                         "(before the last move):")
            parts.append(("image", prev[0]))
            parts.append(f"Since then the gripper turned {t:+.1f} deg, moved out {o:+.1f} cm and up "
                         f"{u:+.1f} cm. Compare the two pictures to see which way things shift in the "
                         "picture for a turn, for out and for up.")
        for label, img in getattr(self, "pending_views", []):
            parts += [label, ("image", img)]
        self.pending_views = []
        if getattr(self, "cube_note", None):
            parts.append(self.cube_note + " (measured on the previous picture.)")
            self.cube_note = None
        if self.shifts.note:
            parts.append(self.shifts.note)
            self.shifts.note = None
        lost = self.shifts.vanish_text()
        if lost:
            parts.append(lost)
        parts.append("Current wrist picture:")
        parts.append(("image", frame))
        self.prev = (frame, here)
        out = self.ask("step", system, parts)
        act, args = out.get("action"), out.get("args", {}) or {}
        self.cube_px = out.get("cube_px")          # raw outline (the side pick judges it itself)
        self.cube_obb = out.get("cube_obb")        # oriented outline (the large pick uses it)
        self.cube = None                           # the model's outline of the object, compared
        good = None
        self.focus_error = ""
        if out.get("demos") is not None:
            self.set_task_demos(out["demos"])
        if out.get("demo"):
            self.focus_error = self.set_focus(out["demo"])
        if isinstance(out.get("notes"), str):          # the model's own memory, kept across steps
            self.notes = out["notes"].strip()[:400]
        if self.bin_phase():
            # a drop or rub place: the outline of the opening or area, compared with its box
            spot_px = out.get("bin_px") if out.get("bin_px") is not None else out.get("spot_px")
            if spot_px is not None:
                kind = self.focus[0]
                colour = MARK_COLOUR[kind]
                self.cube = cube_vs_box(spot_px, self.mark_demo()["box"], 0.0, 99.0)
                if self.cube[0] is not None:
                    txt = re.sub(r" \((about the box's size|[^)]*the box[^)]*)\)", "", self.cube[1])
                    what = {"drop": "the opening", "rub": "the area to rub", "place": "the target"}[kind]
                    self.cube = (self.cube[0], txt.replace("the object", what)
                                 .replace("the green box", f"the {colour} box")
                                 .replace("the box centre", f"the {colour} box centre"))
                    self.cube_note = f"Your last reply's bin_px {spot_px}: {self.cube[1]}."
                    good = spot_px
        elif self.held_demo():
            self.held_px = None
            if out.get("held_px") is not None:
                c = cube_vs_box(out["held_px"], self.held_demo()["held_box"], 0.0, 99.0)
                if c[0] is None:
                    self.held_px = (None, c[1].replace("cube_px", "held_px"))
                else:
                    self.held_px = (c[0], out["held_px"])
                    good = out["held_px"]
        elif out.get("cube_px") is not None:
            self.cube = cube_vs_box(out["cube_px"], self.active_box(),
                                    self.run_cfg.get("grasp_size_min", 0.7),
                                    self.run_cfg.get("grasp_size_max", 1.5))
            if self.cube[0] is not None:
                d, reached = self.action_depth()
                near = self.near_cm()
                if reached and d * 100 <= near:
                    # this close the object may touch the picture edge: only its centre counts
                    self.cube = cube_vs_box(out["cube_px"], self.active_box(),
                                            self.run_cfg.get("grasp_size_min", 0.7),
                                            self.run_cfg.get("grasp_size_max", 1.5), ignore_cut=True)
                    # close in the object always looks larger: do not let the size text say "back off"
                    t = re.sub(r" \((more than the box: too close|larger than the box[^)]*|less than the box: too far)\)",
                               f" (that is expected this close: grasp height is within {near:.0f} cm, "
                               "so only the centre matters now)", self.cube[1])
                    self.cube = (self.cube[0], t)
                self.cube_note = f"Your last reply's cube_px {out['cube_px']}: {self.cube[1]}."
                good = out["cube_px"]
        turn = None
        if good is not None and out.get("cube_turn_deg") is not None:
            try:
                turn = float(out["cube_turn_deg"])
            except (TypeError, ValueError):
                turn = None
        self.shifts.seen(good, turn)               # measure what the last move did
        h = out.get("holding")
        if isinstance(h, str):
            h = {"true": True, "false": False}.get(h.strip().lower())
        if isinstance(h, bool) and (self.hold_unverified or (self.held and not h)):
            was = self.hold_unverified
            self.hold_unverified = False
            self.held = h
            self.tr.speed_scale = 0.5 if self.held else 1.0
            note = ("you said the object is in the jaws: carrying it" if h else
                    ("you said the jaws are empty: a missed grasp; open them and line up again"
                     if was else "you said the object is no longer in the jaws"))
            self.history.append((json.dumps({"holding": h}), note))
            print(f"[{self.step_no}] holding: {h} ({note})")
        err = self.check(act, args)
        if err:
            self.shifts.pending = None             # nothing moved
            self.history.append((json.dumps(out), f"NOT DONE: {err}"))
            print(f"[{self.step_no}] {act} {args}: not done ({err})")
            self.refusals = (self.refusals + [(act, err)])[-3:]
            if len(self.refusals) == 3 and len(set(self.refusals)) == 1:
                raise VLMError(f"the same action was refused three times in a row: {act}: {err}")
            return None
        self.refusals = []
        print(f"[{self.step_no}] {out.get('thought', '')}\n      {act} {args}")
        before_xyz = np.array(self.tr.where()["xyz"])
        roll_before = self.tr.roll_offset()
        if act in MOTION_ACTIONS:
            self.clip.start()
            try:
                res = self.do(act, args)
            finally:
                self.clip.stop()
            self.transition = (act, self.clip.three())
            for i, (img, _) in enumerate(self.transition[1]):
                self.save_image(img, f"move_{self.step_no:03d}_{i}.jpg")
        else:
            res = self.do(act, args)
            self.transition = None
        if act == "done":
            return out
        if (res.ok and act in ("centre", "approach", "nudge", "move_rel") and not self.bin_phase()
                and not self.tilt_demo()):
            note = self.retilt_if_nearer()
            if note:
                res = Result(True, (res.reason + "; " if res.reason else "") + note, self.tr.where()["xyz"])
        elif res.ok and act in ("centre", "approach", "nudge") and self.tilt_demo():
            note = self.retry_place_tilt()
            if note:
                res = Result(True, (res.reason + "; " if res.reason else "") + note, self.tr.where()["xyz"])
        self.shifts.moved(act, args, self.tr.signed_tilt(), before_xyz,
                          np.array(self.tr.where()["xyz"]), bool(res.ok), self.step_no,
                          self.tr.roll_offset() - roll_before)
        msg = result_text(res, self.table_z)
        if not res.ok and act in ("move_to", "move_rel", "centre"):
            msg += self.explain_refusal(act, args, res.reason)
        print("      ->", msg)
        self.history.append((json.dumps({"action": act, "args": args}), msg))
        self.last_act = act
        if res.ok and act in ("push", "grasp", "sidepick", "largepick", "side_place", "shake", "place",
                              "drop", "rub", "mark_corner", "corner_pick", "fold", "open_door",
                              "release", "mark_place",
                              "mark_drop", "mark_rub"):
            self.counts[act] = self.counts.get(act, 0) + 1   # ground truth, for the log only
        if act in ("grasp", "sidepick", "largepick", "corner_pick"):
            # whether something is held is judged from the picture, not the gripper reading
            # (a soft or thin object can leave the jaws almost where empty jaws stop)
            closed = not self.jaws_open() and "not closing" not in res.reason
            self.held = closed                         # for now: carried at half speed, pulled in
            self.hold_unverified = closed
            if closed:
                g = self.tr.joints()[1]
                msg = (re.sub(r"(gripper closed on nothing|holding the object|gripped it \(gripper at "
                              r"[^)]*\) but it slipped out while lifting \(gripper now [^)]*\))",
                              "jaws closed", msg)
                       + f" (gripper reading {g:.0f}, not used). Look at the picture: is the object "
                       'in the jaws? Reply with "holding": true or "holding": false')
                self.history[-1] = (self.history[-1][0], msg)
                print("        (whether it holds the object: the model decides from the picture)")
        elif (act in ("release", "place", "side_place") and res.ok) or act == "open":
            self.held = False
        if not self.held:
            self.folder.holding = False
        self.tr.speed_scale = 0.5 if self.held else 1.0   # carrying: slower, so a loaded arm keeps up
        if act in ("grasp", "sidepick", "largepick") and self.held:
            note = self.carry_in(act)
            if note:
                msg += f"; {note}"
                print("        " + note)
                self.history[-1] = (self.history[-1][0], msg)
        if act == "open" and res.ok:
            self.send_sequence = True              # about to line up a grasp: show the demo again
        if act in ("approach", "grasp", "place", "release"):
            self.moved_objects = True      # it may have moved an object (even a failed pick)
        if act not in ("survey", "review_survey"):
            self.since_survey.append(f"step {self.step_no}: thought '{out.get('thought', '')}'; "
                                     f"{act} {json.dumps(args)} -> {msg}")
        self.write_log(kind="action", step=self.step_no, action=act, args=args, result=msg,
                       ok=bool(res.ok), frame=self.save_image(self.cam.fresh(), f"after_{self.step_no:03d}.jpg"))
        return None

    def explain_refusal(self, act, a, reason):
        """The translator's refusals are about its own safety checks; say in plain words
        what the model could do instead (only for heights, which it cannot see)."""
        if "too low" not in reason:
            return ""
        tr = self.tr
        start = np.array(tr.where()["xyz"])
        if act == "move_to":
            end = from_cyl(a["angle_deg"], a["out_cm"], a["up_cm"], self.table_z)
        elif act == "move_rel":
            end = rel_target(start, a["turn_deg"], a["out_cm"], a["up_cm"])
        elif act == "centre" and self.level_phase():
            q = tr.joints()[0]
            # (the gripper stays at the drop demo's height, see below)
            ac, al = tr.jaw_axes(q)
            d = ac * a.get("across_cm", 0) / 100 + al * a.get("along_cm", 0) / 100
            d[2] = 0.0
            end = start + d
        else:
            return ""
        if self.level_phase():                            # it goes at the drop demo's height
            end = np.array(end, float)
            end[2] = self.mark_z(end[0], end[1])
        worst, where = None, None
        for f in np.linspace(0, 1, 21):                   # along the way, end included
            p = start + (end - start) * f
            fl = tr.floor_z(p[0], p[1])
            if fl is not None and (worst is None or fl > worst):
                worst, where = fl, p
        if worst is None:
            return ""
        lowest = worst + tr.s["clearance"]
        a_, r_, _ = cyl(where, self.table_z)
        up = round((lowest - self.table_z) * 100, 1)
        if self.level_phase() and act in ("move_to", "move_rel", "centre"):
            demo = self.mark_demo()["up_cm"]
            kind = self.focus[0]
            return (f" || In plain words: while lining up the {kind} place, the gripper always goes to "
                    f"the {kind} demo's height ({demo:.1f} cm up); your up_cm is not used. Around angle "
                    f"{a_:+.0f} deg, {r_} cm out, the lowest allowed height is {up} cm up (something "
                    f"there was recorded high), so it cannot be done there. Do not retry higher "
                    f"numbers. Try the place's other side or a spot nearer the base; if it can only be "
                    f"lined up there, finish with done (success false) and say that the object must be "
                    f"moved to a lower-recorded spot or the {kind} demo taught higher (above {up} cm).")
        return (f" || In plain words: around angle {a_:+.0f} deg, {r_} cm out, the lowest allowed "
                f"height is {up} cm up (something there was recorded high). This move goes lower "
                f"than that. Stay above {up} cm up there, or go around that spot.")

    def look_here(self):
        """Look from where the gripper is: keep the jaw tips in place and tilt the gripper
        in steps, a picture at each: the current tilt, 25 degrees down (toward the base),
        +25 and +50 degrees up (outward), as far as the arm allows (down to -45). Ends at
        the tilt it started with."""
        tr = self.tr
        t0 = tr.signed_tilt()
        views, done = [], set()
        for extra in (0, -25, 25, 50):
            got = None
            if extra == 0:
                got = t0
            elif extra < 0:
                want = max(t0 + extra, -45)
                for t in range(int(round(want)), int(round(t0)) - 9, 5):    # as far as it can
                    if t in done:
                        break
                    if tr.orient(t).ok:
                        got = tr.signed_tilt()
                        break
            else:
                want = t0 + extra
                for t in range(int(round(want)), int(round(t0)) + 9, -5):   # as far as it can
                    if min(t, 90) in done:
                        break
                    if tr.orient(min(t, 90)).ok:
                        got = tr.signed_tilt()
                        break
            if got is None or round(got) in done:
                continue
            done.add(round(got))
            time.sleep(0.3)
            q, _ = tr.joints()
            way = ("tipped back toward the base (looking nearer the base)" if got < -1 else
                   "more tilt = looking further out")
            views.append((f"Look picture from here: gripper at " + cyl_text(tr.fk(q)[:3, 3], self.table_z)
                          + f", tilted {got:.0f} degrees from straight down ({way}). If the object is "
                          f"in this picture, go there with move_to at this same spot and tilt_deg "
                          f"{got:.0f}, then line up (centre, approach).",
                          self.cam.fresh()))
        o = tr.orient(t0)                                # back to the tilt it had
        self.pending_views = views
        for i, (_, img) in enumerate(views):
            self.save_image(img, f"look_{self.step_no:03d}_{i}.jpg")
        return Result(bool(views), f"took {len(views)} pictures from here, tilting down and up; they "
                      "are shown in the next step" + ("" if o.ok else f" (could not tilt back: {o.reason})"),
                      tr.where()["xyz"])

    def look(self, angle_deg):
        """Look along one direction from the base: go up (look_cm above the table,
        look_r_cm out) and take 3 pictures there, with the gripper pointing down, tipped
        about 35 degrees outward, and about 70 degrees outward, so they show the table
        from near the arm out to far along that direction. The pictures go to the model
        in the next step. Ends pointing down again."""
        tr, rc = self.tr, self.run_cfg
        a = math.radians(angle_deg)
        r = rc.get("look_r_cm", 18.0) / 100
        x, y = r * math.cos(a), r * math.sin(a)
        f = tr.floor_z(x, y)
        if f is None:
            return Result(False, f"direction {angle_deg:.0f} deg: no recorded area {r*100:.0f} cm out",
                          tr.where()["xyz"])
        z = max(self.table_z + rc.get("look_cm", 15.0) / 100, f + 0.05)
        res = tr.move_to(x, y, z)
        if not res.ok:
            return res
        p = np.array(tr.where()["xyz"])
        views, q_down = [], tr.joints()[0]
        k, down = tr._down_axis(p[0], p[1])
        outward = np.array([p[0], p[1], 0.0]) / max(math.hypot(p[0], p[1]), 1e-6)
        for tilt in (0, 45, 90):                         # down, halfway, level with the table
            if tilt == 0:
                tr.point_down()
            else:
                # the gripper's pointing direction tipped `tilt` degrees from down toward
                # outward (90 = level, looking straight out); only the direction is fixed.
                # Where the arm cannot tip that far, it tips as far as it can (15 deg less
                # each try, down to 30)
                # Tip about the wrist, not about the jaw tips: the tips swing out and up by
                # the gripper's length, and the arm keeps roughly the same posture (tipping
                # level about the tips would need the wrist close to the base).
                q_t, L = None, rc.get("gripper_len_cm", 10.0) / 100
                for t in range(tilt, 29, -15):
                    rt = math.radians(t)
                    a = math.cos(rt) * down + math.sin(rt) * outward
                    a /= np.linalg.norm(a)
                    p_t = p + outward * L * math.sin(rt) + np.array([0, 0, L * (1 - math.cos(rt))])
                    if tr.check_point(p_t):
                        continue
                    for seed in (tr.joints()[0], tr.nearest_seed(p_t)):
                        if seed is None:
                            continue
                        qq, err, ang = tr._solve_axis(seed, p_t, a, k)
                        if err <= 0.004 and ang <= 5:
                            q_t = qq
                            break
                    if q_t is None:                       # another solver, as the sweep uses
                        import sweep
                        qq, got = sweep.pitched_ik(tr, tr.joints()[0], p_t, t)
                        if qq is not None and got == t:
                            q_t = qq
                    if q_t is not None:
                        break
                if q_t is None:
                    continue
                plan, why = tr.joint_path(tr.joints()[0], q_t)
                if plan is None or tr._execute(np.array(plan), speed=0.03):
                    continue
            time.sleep(0.3)
            q, _ = tr.joints()
            views.append((f"Look picture (direction {angle_deg:+.0f} deg): gripper at "
                          + cyl_text(tr.fk(q)[:3, 3], self.table_z)
                          + f", tilted {camera_tilt_deg(tr, q):.0f} degrees from straight down "
                          "(more tilt = looking further out along this direction):",
                          self.cam.fresh()))
        plan, _ = tr.joint_path(tr.joints()[0], q_down)      # point down again
        if plan is not None:
            tr._execute(np.array(plan), speed=0.03)
        self.pending_views = views
        for i, (_, img) in enumerate(views):
            self.save_image(img, f"look_{self.step_no:03d}_{i}.jpg")
        return Result(bool(views), f"took {len(views)} pictures; they are shown in the next step",
                      tr.where()["xyz"])

    def centre_move(self):
        """The nudge (across_cm, along_cm) that should bring the outlined object's centre onto
        the green box centre, and a note; or (None, reason)."""
        cube = getattr(self, "cube", None)
        bin_ = self.bin_phase()
        if not cube or cube[0] is None:
            if bin_:
                return None, ("centre needs \"bin_px\" in the same reply: your outline of the bin's "
                              "opening in the current picture" + ("" if not cube else f" ({cube[1]})"))
            return None, ("centre needs \"cube_px\" in the same reply: your outline of the object in the "
                          "current picture" + ("" if not cube else f" ({cube[1]})"))
        c = cube[0]
        tol = self.centre_tol()
        spot = (self.focus, round(self.tr.where()["xyz"][0], 2), round(self.tr.where()["xyz"][1], 2))
        if (self.level_phase() and not self.at_mark_pose()     # not yet where the demo looked from:
                and getattr(self, "mark_pose_tried", None) != spot):   # go there, once per spot
            self.mark_pose_tried = spot
            k = self.focus[0]
            return np.zeros(2), (f"first down to the {k} demo's height and tilt, above the same spot "
                                 f"(the picture is only comparable with the demo's from there): outline "
                                 f"it again and centre")
        if abs(c["dx"]) <= tol and abs(c["dy"]) <= tol:
            if bin_:
                k = self.focus[0]
                return None, (f"already centred on the {MARK_COLOUR[k]} box (within "
                              f"{tol*100:.0f}% of its size): mark_{k}")
            return None, ("already centred on the green box (within "
                          f"{tol*100:.0f}% of its size): approach or grasp")
        box = self.active_box()
        want = np.array([-c["dx"] * (box[2] - box[0]), -c["dy"] * (box[3] - box[1])])  # picture fractions
        per_cm = self.run_cfg.get("nudge_picture_per_cm", 0.06)
        dirs = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
        m = self.run_cfg.get("nudge_picture") or {}
        prior = {k: tuple(per_cm * np.array(dirs[m[k]])) if m.get(k) in dirs else None
                 for k in ("across", "along")}
        X, how, probe = self.shifts.nudge_matrix(prior)
        lim = min(self.run_cfg.get("centre_max_cm", 2.0), self.run_cfg.get("fine_move_cm", 2.0))
        if X is None:                      # not known yet: a small test move along one axis
            v = np.array([0.7, 0.0] if probe == "across" else [0.0, 0.7])
            return v, (f"a test move ({probe} +0.7 cm) to measure which way {probe} shifts the "
                       "picture")
        sh, err = self.shifts, math.hypot(*want)
        if sh.err_step != self.step_no:               # once per step: did the last move help?
            if sh.prev_err is not None:
                sh.gain_f = max(0.25, sh.gain_f * 0.5) if err > sh.prev_err * 1.05 else 1.0
            sh.prev_err, sh.err_step = err, self.step_no
        v = self.run_cfg.get("centre_gain", 0.7) * sh.gain_f * np.linalg.solve(X.T, want)
        n = math.hypot(*v)
        if n > lim:
            v = v * lim / n
        how = how + (f" (half steps: the last move went the wrong way)" if sh.gain_f < 1 else "")
        return v, f"{how} shifts: aiming to move the object {self.shifts.word(want[0], 'right', 'left')} " \
                  f"and {self.shifts.word(want[1], 'down', 'up')} in the picture"

    def demo_actions_text(self):
        t = ""
        if self.demos.get("sidepick"):
            t += SP.PROMPT
        if self.demos.get("largepick"):
            t += LP.PROMPT
        if self.demos.get("fold"):
            t += FO.PROMPT
        if self.demos.get("opendoor"):
            t += OD.PROMPT
        t += SH.PROMPT
        if self.demos.get("push"):
            t += ('- "push"     args {{}}: with a push demo named in "demo" and the button lined up on its\n'
                  '  green box at about its size (cube_px in the same reply): close the jaws, go the\n'
                  '  demo\'s push distance straight down (less if it meets resistance), back up.\n'
                  ).replace("{{}}", "{}")
        if self.demos.get("place"):
            t += ('- "mark_place" args {}: no motion. Saves the lined-up target (bin_px centred on the cyan\n'
                  '  box, release point within the demo\'s distance, the place demo named in "demo"),\n'
                  '  BEFORE picking the object.\n'
                  '- "place"    args {}: holding the object, with "held_px" (your outline of the held object)\n'
                  '  in the same reply: back to the marked place, shift by how far the object sits off the\n'
                  '  magenta box, the demo\'s place motion (forward to the release point, open, back out).\n'
                  '  Does not look for the target.\n')
        if self.demos.get("rub"):
            t += ('- "mark_rub" args {}: no motion. Saves the lined-up rub place (bin_px centred on the blue\n'
                  '  box, the rub demo named in "demo"), BEFORE picking the tool.\n'
                  '- "rub"      args {}: holding the tool: back to the marked rub spot, lower to the demo\n'
                  '  contact height, stroke back and forth, lift. Does not look.\n')
        return t

    def drop_text(self):
        names = [f"{k}_{n}" for k, v in self.demos.items() for n in v]
        if names:
            td = getattr(self, "task_demos", None)
            chosen = ("" if td is None else
                      f"\nDemos chosen for this job (only these count; drop, place and rub ones must be "
                      f"marked before picking): {', '.join(sorted(td)) or 'none'}. To change the choice, "
                      f"add \"demos\": [...] to a reply.")
            return DEMO_TEXT.format(names=", ".join(names), near=f"{self.near_cm():.1f}",
                                    sidepick_line=(SP.DEMO_LINE if self.demos.get("sidepick") else "")
                                    + (LP.DEMO_LINE if self.demos.get("largepick") else "")
                                    + (FO.DEMO_LINE if self.demos.get("fold") else "")
                                    + (OD.DEMO_LINE if self.demos.get("opendoor") else "")) + chosen
        return DROP_NO_DEMO

    def nudge_text(self):
        """What nudge does in the picture, from vlm_config.json "nudge_picture" (set after
        check_axis.py --nudge), e.g. {"across": "left", "along": "down"}: the way the
        OBJECT moves in the picture for across +1 / along +1."""
        m = self.run_cfg.get("nudge_picture") or {}
        opp = {"left": "right", "right": "left", "up": "down", "down": "up"}
        out = []
        for k in ("across", "along"):
            if m.get(k) in opp:
                out.append(f"{k}_cm + moves the object {m[k].upper()} in the picture, {k}_cm - moves it "
                           f"{opp[m[k]].upper()}")
        return ("; ".join(out) + " (measured on this robot)") if out else \
            "which way each moves the object in the picture is measured during the run (see the table)"

    def drop_height(self, x, y):
        """drop_cm above the highest recorded surface within ~6 cm of (x, y) (a container's
        rim may be next to the spot), or None outside the recorded area."""
        tr = self.tr
        f = tr.floor_z(x, y)
        if f is None:
            return None
        for dx in np.arange(-0.06, 0.061, 0.02):
            for dy in np.arange(-0.06, 0.061, 0.02):
                if dx * dx + dy * dy <= 0.0037:
                    fn = tr.floor_z(x + dx, y + dy)
                    if fn is not None:
                        f = max(f, fn)
        return f + self.run_cfg.get("drop_cm", 5.0) / 100

    def carry_in(self, act="grasp"):
        """Right after a grasp that holds: lift and pull the load in toward the base (to about
        22 cm out) before any travel, so the drop or place starts from a pose where the
        shoulder is not straining, and only goes out at the end. After a side pick the gripper
        is near level, which is only reachable far out, and "shake" needs it so: then pull in
        only to 28 cm, keeping the gripper's direction, or not at all. A note, or ''."""
        tr = self.tr
        x, y, z = tr.where()["xyz"]
        r = math.hypot(x, y)
        if act == "sidepick":
            if r <= 0.30:
                return ""
            k = 0.28 / r
            q, _ = tr.joints()
            ka, a = tr._axis(q)
            plan, why = tr._axis_line(q, np.array([x * k, y * k, z]), a, ka)
            if plan is None:
                return ""                          # cannot keep the direction: carry from here
            why = tr._execute(np.array(plan), speed=0.02)
            if why:
                return f"could not pull the load in to carry it ({why}); carrying from here"
            return "pulled the load in to 28 cm out to carry it, gripper direction kept"
        if r <= 0.24:
            return ""
        k = 0.22 / r
        tx, ty = x * k, y * k
        f = tr.floor_z(tx, ty)
        tz = z if f is None else max(z, f + tr.s["lift_height"])
        m = tr.move_to(tx, ty, tz)
        if m.ok:
            return f"pulled the load in to {math.hypot(tx, ty) * 100:.0f} cm out to carry it"
        return f"could not pull the load in to carry it ({m.reason}); carrying from here"

    def check(self, act, args):
        """Reason the action cannot be done as written, or ''."""
        if act not in self.actions:
            return f"unknown action {act!r}; use one of {', '.join(self.actions)}"
        if self.hold_unverified and act != "done":
            return ('first say whether the object is in the jaws: look at the current picture and '
                    'add "holding": true or "holding": false to your reply (with the action you '
                    'want next)')
        if (act == "done" and (args or {}).get("success") in (True, "true", "True") and self.held
                and any(self.uses(k) for k in ("drop", "place"))):
            return ("still holding the object: the job's drop/place has not happened, so it is not a "
                    "success. Use \"drop\"/\"place\" if attempts are left; otherwise finish with done "
                    "and success false")
        if self.held and self.folder.holding:      # a towel corner in the jaws
            why = self.folder.held_check(act)
            if why:
                return why
            if act == "done" and (args or {}).get("success") in (True, "true", "True"):
                return ('the towel is still in the jaws: "fold" it onto the marked place, or '
                        '"release" it, before finishing')
        if act == "move_rel" and any(k in args for k in self.actions[act]):
            for k in self.actions[act]:            # a missing part of a small correction: 0
                args.setdefault(k, 0.0)
        for k in self.actions[act]:
            if k not in args:
                return f"{act} needs {', '.join(self.actions[act])}"
            if k.endswith("_cm") or k.endswith("_deg"):
                try:
                    args[k] = float(args[k])
                except (TypeError, ValueError):
                    return f"{k} must be a number"
        if "tilt_deg" in args:
            if act not in ("move_to", "move_rel"):
                return "tilt_deg is not used with this action"
            try:
                args["tilt_deg"] = float(args["tilt_deg"])
            except (TypeError, ValueError):
                return "tilt_deg must be a number"
            if not -45 <= args["tilt_deg"] <= 90:
                return ("tilt_deg must be between -45 (tipped back toward the base) and 90 "
                        "(level); 0 is straight down")
        if getattr(self, "focus_error", ""):
            return self.focus_error
        if act in SP.ACTIONS:
            return self.side.check(act, args)
        if act in SH.ACTIONS:
            return SH.check(self, act, args)
        if act in LP.ACTIONS:
            return self.large.check(act, args)
        if act in FO.ACTIONS:
            return self.folder.check(act, args)
        if act in OD.ACTIONS:
            return self.door.check(act, args)
        if (act in ("centre", "approach", "grasp", "nudge", "move_rel") and not self.held
                and self.act_demo(("opendoor",))):
            return "opening a door has its own actions: door_above, door_centre, open_door"
        if (act in ("centre", "approach", "grasp", "nudge", "move_rel") and not self.held
                and self.act_demo(("fold",))):
            return ("this is a fold: it has its own actions: fold_above, fold_centre, mark_corner, "
                    "corner_pick, fold")
        if (act in ("centre", "approach", "grasp", "nudge", "move_rel") and not self.held
                and self.act_demo(("largepick",))):
            return ('this is a large pick: it has its own actions: large_above, large_centre, '
                    'largepick')
        if (act in ("centre", "approach", "grasp", "nudge", "move_rel") and not self.held
                and self.act_demo(("sidepick",))):
            return ('this is a side pick: it has its own actions: side_above, side_centre, '
                    'sidepick')
        if act == "go_seen":
            n = len(getattr(self, "survey_poses", []) or [])
            if not n:
                return "there are no survey pictures to go back to (survey first)"
            try:
                k = int(args["picture"])
            except (TypeError, ValueError):
                return "picture must be a survey picture number"
            if not 1 <= k <= n:
                return f"picture must be 1 to {n} (the survey pictures)"
            args["picture"] = k
            if self.held:
                return ("not while holding: use the marked spots (drop or rub with no args)")
        if (act == "move_to" and not self.held and getattr(self, "last_act", None) != "look"
                and self.seen_for_now()):
            name, k = self.seen_for_now()
            return (f"the survey saw {name} in picture {k}: do not go to an estimated position; "
                    f'use "go_seen" {{"picture": {k}}} (or another picture it was seen in), then '
                    f"follow it in the picture from there")
        spots = [k for k in MARK_KINDS if getattr(self, k + "_spot", None)]
        if self.held and spots and any(self.demos.get(k) for k in MARK_KINDS):
            allowed = {"done"} | {k for k in spots}
            if "drop" not in spots:
                allowed.add("release")
            if act not in allowed:
                return ("the marked places cannot be seen while holding (the object covers the "
                        "picture): use " + " or ".join(f'"{k}"' for k in sorted(allowed - {"done", "release"}))
                        + " with no args; it goes back to the marked spot")
        if act == "drop" and self.demos.get("drop") and "angle_deg" in args:
            return ("with a drop demo, use \"drop\" with no args: it goes back to the marked spot "
                    "(the container cannot be seen while holding)")
        if act == "place" and not self.demos.get("place"):
            for k in ("angle_deg", "out_cm"):
                if k not in args:
                    return "place needs angle_deg, out_cm"
                try:
                    args[k] = float(args[k])
                except (TypeError, ValueError):
                    return f"{k} must be a number"
        if act == "place" and self.demos.get("place"):
            if "angle_deg" in args:
                return ("with a place demo, use \"place\" with no args (and held_px): it goes back to "
                        "the marked place")
            if not self.place_spot:
                return "no place marked: mark it (mark_place) before picking"
            if not self.held:
                return "place needs the object held in the jaws: pick it first"
            hp = self.held_px
            if hp is None:
                return ('place needs "held_px" in the same reply: your outline of the held object in '
                        "the current picture (the magenta box shows where it sat in the demo)")
            if hp[0] is None:
                return hp[1]
            v, u, why = self.place_shift(hp[0])
            if v is None:
                return why
            if u > self.held_demo()["size_cm"] / 2 and not args.get("anyway"):
                return (f"the object sits {u:.1f} cm off where the demo held it (more than half its "
                        f"width, {self.held_demo()['size_cm']:.1f} cm): a place would likely miss. Put it "
                        "down (release) and pick it again; or place with args {\"anyway\": true}")
            self.place_plan = (v, u, why)
        mp = None if self.held else self.marking_place()
        if mp and act == "approach" and args.get("forward_cm", 0) > 0:
            dep, reached = self.action_depth()
            closest = mp.get("distance_cm", 4.0) - self.run_cfg.get("place_closer_cm", 0.5)
            if reached and args["forward_cm"] / 100 > dep - closest / 100 + 0.002:
                return (f"not that far: the release point is {dep*100:.1f} cm ahead and the gripper "
                        f"stays at least {closest:.1f} cm back from it while lining up; approach at "
                        f"most {max(0.0, dep*100 - closest):.1f} cm, or mark_place")
        if mp and act == "mark_place" and mp.get("tilt_deg") is not None:
            off = self.tr.signed_tilt() - float(mp["tilt_deg"])
            if abs(off) > 3:
                note = self.retry_place_tilt()             # try the demo's tilt right here first
                if note:
                    return "not marking yet: " + note + ", then mark_place"
            off = self.tr.signed_tilt() - float(mp["tilt_deg"])
            if abs(off) > self.run_cfg.get("place_tilt_tol_deg", 10.0):
                return (f"not marking yet: the gripper is tilted {self.tr.signed_tilt():.0f} deg from "
                        f"straight down, the place demo was {float(mp['tilt_deg']):.0f} deg (a place at "
                        f"another tilt sets the object down tilted and it falls), and that tilt cannot "
                        f"be reached here: approach to come lower (the controller tries the demo's tilt "
                        f"again after each centre and approach), then mark")
        if mp and act == "mark_place":
            dep, reached = self.action_depth()
            if not reached:
                return ("not marking yet: the target is further than "
                        f"{self.tr.s['grasp_seek_max']*100:.0f} cm ahead: approach first")
            if dep * 100 > self.near_cm() + 0.05:
                closest = mp.get("distance_cm", 4.0) - self.run_cfg.get("place_closer_cm", 0.5)
                return (f"not marking yet: the release point is {dep*100:.1f} cm ahead; mark it "
                        f"between {closest:.1f} and {self.near_cm():.1f} cm (the demo's distance or a "
                        f"little closer, so the target looks as large as in the demo or larger): "
                        f"approach {dep*100 - self.near_cm() + 0.3:.1f} cm or so, centre again, then mark_place")
        if act in ("mark_drop", "mark_rub", "mark_place"):
            kind = act[5:]
            if self.demos.get(kind) and (not self.focus or self.focus[0] != kind):
                names = ", ".join(f'"{kind}_{n}"' for n in self.demos[kind])
                return f'say which {kind} demo you are marking: add "demo": one of {names}'
            if self.demos.get(kind) and getattr(self, kind + "_spot", None):
                return f"the {kind} spot is already marked"
        if act == "rub":
            if not self.rub_spot:
                return "no rub spot marked: mark it (mark_rub) before picking the tool"
            if not self.held:
                return "rub needs the tool held in the jaws: pick it first"
        if act == "push":
            d = self.act_demo(("push",))
            if not d:
                names = ", ".join(f'"push_{n}"' for n in self.demos.get("push", {}))
                return f'say which push demo: add "demo": one of {names}'
            c = getattr(self, "cube", None)
            tol = self.run_cfg.get("grasp_center_tol", 0.25)
            if not c or c[0] is None:
                return "push needs \"cube_px\" in the same reply: your outline of the button"
            if abs(c[0]["dx"]) > tol or abs(c[0]["dy"]) > tol:
                return "not pushing yet: it is not centred on the green box: use centre. " + c[1]
            smin = self.run_cfg.get("push_size_min", 0.9)
            smax = self.run_cfg.get("push_size_max", 1.1)
            if not smin <= c[0]["size"] <= smax:      # as close as in the demo: about the box's size
                return (f"not pushing yet: {c[1]}; the push goes a fixed {PU.push_cm(d):.1f} cm from "
                        f"where the demo picture was taken, so get it to {smin} to {smax}x the box "
                        "with approach (or back) and centre first")
        if act == "grasp" and not args.get("no_mark") and not self.held:
            unmarked = [k for k in MARK_KINDS if self.uses(k) and not getattr(self, k + "_spot", None)]
            if unmarked:
                return ("mark the " + " and ".join(unmarked) + " spot first (a held object hides the "
                        "picture): name its demo, line it up and mark it; or grasp with args "
                        "{\"no_mark\": true} if this job needs no " + " or ".join(unmarked))
        if self.bin_phase():
            kind = self.focus[0]
            colour = MARK_COLOUR[kind]
            if act in ("grasp", "push") or (act == "approach" and kind != "place"):
                return (f"first line up and mark the {kind} spot (demo {kind}_{self.focus[1]}): while it "
                        f"is not marked the gripper stays at the demo's height, so line the place up "
                        f"with the {colour} box using centre, then mark_{kind}")
            if act in ("mark_drop", "mark_rub", "mark_place"):
                c = getattr(self, "cube", None)
                tol = (self.centre_tol() if act == "mark_place" else 0.15 if act == "mark_drop"
                       else self.run_cfg.get("grasp_center_tol", 0.25))
                if not c or c[0] is None:
                    return (f"{act} needs \"bin_px\" in the same reply: your outline of the place, "
                            f"centred on the {colour} box")
                if abs(c[0]["dx"]) > tol or abs(c[0]["dy"]) > tol:
                    return (f"it is not centred on the {colour} box yet (needed: within "
                            f"{tol*100:.0f}% of its size): use centre. " + c[1])
                if act in ("mark_drop", "mark_rub") and not self.at_mark_pose():
                    dz, dt = self.mark_pose_off()
                    return (f"the gripper is {abs(dz):.1f} cm {'above' if dz > 0 else 'below'} the {kind} "
                            f"demo's height and {abs(dt):.0f} deg off its tilt (needed: within 2 cm and "
                            f"10 deg), and it cannot get nearer here: go_seen the place's survey picture "
                            f"again, or try a spot nearer or further from the base")
        if act in ("approach", "grasp") and not self.held and not self.jaws_open():
            if act == "grasp" or args.get("forward_cm", 0) > 0:
                return (f"open the jaws first (as in the demo picture): they are at "
                        f"{self.tr.joints()[1]:.0f}, open is {self.tr.s['gripper_open']:.0f}")
        self.retilt_now = False
        if (getattr(self, "seen_tilt", False) and not self.held and not self.bin_phase()
                and act in ("centre", "approach", "grasp")):
            cube = getattr(self, "cube", None)
            tol = self.run_cfg.get("centre_tol", 0.1)
            if cube and cube[0] is not None and abs(cube[0]["dx"]) <= tol and abs(cube[0]["dy"]) <= tol:
                self.retilt_now = True                 # do() picks the angle for this spot first
                if act == "centre":
                    return None
        if act == "centre":
            v, why = self.centre_move()
            if v is None:
                return why
            self.centre_plan = (v, why)
        if (act in ("move_to", "move_rel") and not self.held and self.jaws_open() and not self.bin_phase()
                and not (act == "move_to" and getattr(self, "last_act", None) == "look")):
            cube = getattr(self, "cube", None)
            if cube and cube[0] is not None:
                return ("while lining up a grasp (jaws open, object in the picture) use centre to "
                        "bring it onto the green box and approach to close in; move_to and move_rel "
                        "only when the object is not in the picture (then leave out cube_px)")
        if act == "rotate":
            step = self.tr.s["roll_step_max"]
            if abs(args["deg"]) > step + 1e-6:
                return f"rotate turns at most {step:.0f} deg per step"
            cube = getattr(self, "cube", None)
            if not cube or cube[0] is None:
                return ("rotate needs \"cube_px\" (and \"cube_turn_deg\") in the same reply: turn the "
                        "jaws only once the object is centred on the green box")
            if cube[0]["far_off"]:
                return ("centre the object on the green box first (nudge): turning the jaws also "
                        "swings the picture, and an off-centre object could leave it. " + cube[1])
        if act == "nudge":
            mc = self.run_cfg.get("fine_move_cm", 2.0)
            if math.hypot(args["across_cm"], args["along_cm"]) > mc + 1e-6:
                return f"nudge moves at most {mc:.0f} cm (across and along together)"
        if act == "approach" and args["forward_cm"] > 0:
            cube = getattr(self, "cube", None)
            tol = self.centre_tol()
            edge_ok = (not self.held and self.marking_place() and cube and cube[0]
                       and abs(cube[0]["dx"]) <= tol and abs(cube[0]["dy"]) <= tol)
            # lining up a place target: centred is enough even if the outline touches an edge
            # (approach is limited to the demo's distance from the release point anyway)
            if cube and cube[0] and cube[0]["far_off"] and not edge_ok:
                return ("centre the object on the green box first (the centre action): approaching zooms in on "
                        "the middle of the picture, so an object near the edge or off the box centre "
                        "would leave the picture. " + cube[1])
        if act == "approach" and abs(args["forward_cm"]) > self.tr.s["approach_max"] * 100 + 1e-6:
            return f"approach moves at most {self.tr.s['approach_max']*100:.0f} cm (forward or back)"
        if act == "grasp":
            cube = getattr(self, "cube", None)
            if cube is None:
                return ("grasp needs \"cube_px\" in the same reply: your outline of the object in the "
                        "current picture")
            if cube[0] is None:
                return cube[1]
            c, ctol = cube[0], self.run_cfg.get("grasp_center_tol", 0.25)
            smin, smax = self.run_cfg.get("grasp_size_min", 0.9), self.run_cfg.get("grasp_size_max", 1.02)
            why = []
            d, reached = self.tr.grasp_depth()
            near = self.near_cm() / 100
            if c["cut"]:
                why.append("the object runs off the edge of the picture (too close or off centre)")
            # close in, the object always looks larger than the box: only the distance counts
            if not (reached and d <= near):
                if c["size"] > smax:
                    why.append(f"it is {c['size']:.2f}x the box: too close, approach back a little")
                elif c["size"] < smin:
                    why.append(f"it is {c['size']:.2f}x the box: too far, approach forward a little")
            if abs(c["dx"]) > ctol or abs(c["dy"]) > ctol:
                why.append("its centre is not on the box centre (" + cube[1].split("; its centre is ")[1]
                           + "): use centre")
            if not reached:
                why.append(f"grasp height is more than {self.tr.s['grasp_seek_max']*100:.0f} cm ahead "
                           "along the gripper (the jaws would close on nothing): approach forward in "
                           "steps of 1 to 2 cm, re-centring after each, until the Now line gives the "
                           "distance")
            if reached and d > near:
                why.append(f"the jaws are still {d*100:.1f} cm from grasp height (where the demo "
                           f"closed; at most {near*100:.1f} cm to grasp). From up here the picture "
                           "does not show where the jaws will meet the object: approach forward in "
                           "steps of 1 to 2 cm, re-centring with centre after each step, then grasp: the controller goes the rest of the way"
                           + self.approach_shift_text())
            if why:
                return "not grasping yet: " + "; ".join(why)
            if self.n_pick >= self.run_cfg["max_pick_attempts"]:
                return "no grasp attempts left; finish with done"
        if act == "open" and self.held:
            return "the jaws are holding something; use release or drop to let go"
        if act == "move_rel":
            mt, mc = self.run_cfg.get("fine_turn_deg", 5.0), self.run_cfg.get("fine_move_cm", 2.0)
            if abs(args["turn_deg"]) > mt + 1e-6:
                return f"move_rel turns at most {mt:.0f} deg; use move_to for bigger turns"
            if math.hypot(args["out_cm"], args["up_cm"]) > mc + 1e-6:
                return (f"move_rel moves at most {mc:.0f} cm (out and up together); use move_to for "
                        "longer moves")
        if act == "survey":
            if not self.moved_objects:
                return ("survey not allowed: none of your actions has moved an object since the "
                        "last survey, so it would show the same. Use review_survey (the same "
                        "pictures again, no motion) or look (fresh pictures in one direction)")
            if self.n_survey >= self.run_cfg.get("max_surveys", 2):
                return "no surveys left; use review_survey or look"
        if act == "review_survey" and self.n_review >= self.run_cfg.get("max_reviews", 3):
            return "no survey reviews left; use look and the wrist picture"
        if act == "release" and self.need_check:
            return ("after drop, first check that the container's opening is right under the held "
                    "object: make a small centring move (move_rel) or look, then release")
        if act == "drop":
            given = [k for k in ("angle_deg", "out_cm") if k in args]
            if len(given) == 1:
                return "drop needs both angle_deg and out_cm, or neither (then: the marked drop spot)"
            if given:
                try:
                    args["angle_deg"], args["out_cm"] = float(args["angle_deg"]), float(args["out_cm"])
                except (TypeError, ValueError):
                    return "angle_deg and out_cm must be numbers"
            elif not getattr(self, "drop_spot", None):
                return "no drop spot marked yet: use mark_drop above the container first, or give angle_deg and out_cm"
        if act in ("place", "drop"):
            if self.n_place >= self.run_cfg["max_place_attempts"]:
                return "no place attempts left; finish with done"
            if not self.held:
                return "the jaws are not holding anything (by your last \"holding\"); pick first"
        return ""

    def place_shift(self, c):
        """From the held object's offset c (cube_vs_box against the demo's held box, in box
        widths) the move (across, along in cm) that puts the object where the demo had it
        over the target: the object sits u cm off; the picture directions come from the
        measured nudge shifts. Returns (v, u, text) or (None, None, reason)."""
        d = self.held_demo()
        hb = d["held_box"]
        size = float(d["size_cm"])
        u_pic = np.array([c["dx"] * size, c["dy"] * size])          # cm, picture directions
        u = float(math.hypot(*u_pic))
        if u < 0.2:
            return np.zeros(2), u, "held as in the demo"
        delta = np.array([c["dx"] * (hb[2] - hb[0]), c["dy"] * (hb[3] - hb[1])])
        per_cm = self.run_cfg.get("nudge_picture_per_cm", 0.06)
        dirs = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
        m = self.run_cfg.get("nudge_picture") or {}
        prior = {k: tuple(per_cm * np.array(dirs[m[k]])) if m.get(k) in dirs else None
                 for k in ("across", "along")}
        X, how, _ = self.shifts.nudge_matrix(prior)
        if X is None:
            return None, None, ("cannot tell which way to correct for where the object sits in the "
                                "jaws (no picture shifts measured yet); place with args {\"anyway\": "
                                "true} to let go without the correction")
        # moving the gripper by v shifts the target in the picture by X.T @ v: shift it
        # toward where the held object actually is, by the object's offset in cm
        v = np.linalg.solve(X.T, delta)
        n = math.hypot(*v)
        v = v * u / n if n > 1e-9 else np.zeros(2)
        lim = self.run_cfg.get("place_correct_max_cm", 2.0)
        if math.hypot(*v) > lim:
            v = v * lim / math.hypot(*v)
        return v, u, (f"the object sits {u:.1f} cm off where the demo held it: shifting "
                      f"across {v[0]:+.1f} cm, along {v[1]:+.1f} cm ({how} shifts)")

    def back_to_spot(self, spot, kind):
        """Back to a marked spot in exactly the pose it was marked from: a checked move to its
        position, then a checked joint move to the joints saved there (the same direction, so
        motions along the gripper go where they went when marking). Without saved joints (an
        older mark): the position, then the tilt."""
        tr = self.tr
        x, y, z, tilt = spot[:4]
        r = tr.move_to(x, y, z)
        if not r.ok:
            return Result(False, f"cannot go back to the marked {kind} spot: {r.reason}",
                          tr.where()["xyz"])
        if len(spot) < 5:
            o = tr.orient(tilt)
            if not o.ok:
                return Result(False, f"at the marked {kind} spot, but cannot point the gripper as "
                              f"when it was marked ({o.reason}); not letting go here",
                              tr.where()["xyz"])
            return Result(True, "", tr.where()["xyz"])
        q = tr.joints()[0]
        plan, why = tr.joint_path(q, np.array(spot[4], float), pick=True)
        if plan is None:
            return Result(False, f"at the marked {kind} spot, but cannot get back to the pose it was "
                          f"marked from ({why}); not letting go here", tr.where()["xyz"])
        w = tr._execute(np.array(plan), speed=0.02)
        if w:
            return Result(False, f"stopped going back to the pose the {kind} spot was marked from "
                          f"({w}); not letting go here", tr.where()["xyz"])
        return Result(True, "", tr.where()["xyz"])

    def place_demo(self):
        """Back to the marked place (exact position and tilt), the correction for where the
        object sits in the jaws, open, lift 3 cm."""
        tr = self.tr
        self.n_place += 1
        v, u, why = getattr(self, "place_plan", (np.zeros(2), 0.0, "no correction"))
        r = self.back_to_spot(self.place_spot, "place")
        if not r.ok:
            return r
        note = ""
        if math.hypot(*v) >= 0.1:
            n = tr.nudge(v[0] / 100, v[1] / 100)
            note += "; " + (why if n.ok else f"correction not made ({n.reason})")
        d = self.demos["place"][self.spot_demo["place"]]
        q = tr.joints()[0]
        p = tr.fk(q)[:3, 3]
        k_, ax = tr._axis(q)
        dep, reached = tr.depth_to(d["release_cm"] / 100, q)
        if not reached:
            return Result(False, "the release point is out of reach along the gripper from the "
                          "marked place" + note, tr.where()["xyz"])
        end = p + ax * dep
        extra = self.run_cfg.get("place_forward_cm", 0.5) / 100
        if extra:                                     # a little further out from the base, same height
            rad = np.array([end[0], end[1], 0.0])
            n = np.linalg.norm(rad)
            if n > 1e-6:
                end = end + rad / n * extra
        r = tr.set_down(end, "placed", down=self.run_cfg.get("place_down_cm", 0.25) / 100)
        if r.ok:
            self.held = False
            self.held_px = None
        return Result(r.ok, "at the marked place" + note + "; " + r.reason + ". Check the picture "
                      "that the object stayed where it was put: if it did, the job may be done "
                      "(done, success true); nothing is held now", tr.where()["xyz"])

    def go_seen(self, k):
        """Back to the exact pose survey picture k was taken from: a checked straight move
        to its position, then a checked joint move to its joints (its tilt), keeping the
        jaws' current turn. Every survey pose lies on the recorded sweep."""
        tr = self.tr
        self.at_seen = True
        xyz_cm, q_s = self.survey_poses[k - 1]
        p = np.array(xyz_cm, float) / 100
        r = tr.move_to(*p)
        if not r.ok:
            return Result(False, f"cannot go back to survey picture {k}: {r.reason}",
                          tr.where()["xyz"])
        q = tr.joints()[0]
        q_t = np.array(q_s, float)
        q_t[4] = q[4]                                  # keep the jaws' turn
        plan, why = tr.joint_path(q, q_t, pick=True)
        note = ""
        if plan is None:
            note = f"; the picture's tilt was not matched ({why})"
        else:
            w = tr._execute(np.array(plan), speed=0.02)
            if w:
                note = f"; the picture's tilt was not fully matched ({w})"
        q = tr.joints()[0]
        k_, ax = tr._axis(q)
        if not self.bin_phase() and not self.tilt_demo() and not tr._graspable(q, ax, k_):
            # the sweep looks straight down, often at a pose where the wrist is at its end:
            # tilt as little as needed so the gripper can follow and close in
            t, q_t = tr.auto_tilt()
            if t is not None:
                o = tr.orient(t, q_end=q_t)
                note += (f"; tilted to {abs(t)} deg from straight down so the gripper can follow "
                         "and close in from here" if o.ok else f"; could not tilt to follow ({o.reason})")
        self.tilt_r = math.hypot(*tr.where()["xyz"][:2]); self.tilt_z = tr.where()["xyz"][2]
        target = None
        if self.marking_place() and self.scene:          # a place target: the demo's own pose
            objs = [o for o in self.scene.get("objects", []) if o.get("role") == "destination"]
            for o in objs:
                if k == o.get("best_picture") or k in (o.get("seen_in") or []):
                    target = o
                    break
            target = target or (objs[0] if objs else None)
        if target is not None and target.get("angle_deg") is not None and target.get("out_cm") is not None:
            why = self.place_pose(float(target["angle_deg"]), float(target["out_cm"]))
            if not why:
                self.seen_tilt = False
                if tr.joints()[1] < tr.s["gripper_open"] - 5:
                    tr.set_gripper(tr.s["gripper_open"])   # jaws fully open: they hide less
                return Result(True, f"at the place demo's pose for {target.get('name')} (its tilt, "
                              f"{float(self.marking_place()['tilt_deg']):.0f} deg, and its distance): "
                              "centre and approach from here, then mark_place", tr.where()["xyz"])
            note += f"; {why}"
        if self.tilt_demo():
            n2 = self.hold_place_tilt()
            if n2:
                note += "; " + n2 + " (the picture changed)"
        self.seen_tilt = not self.bin_phase() and not self.tilt_demo()   # survey angle: finding only
        if self.bin_phase() and tr.joints()[1] < tr.s["gripper_open"] - 5:
            tr.set_gripper(tr.s["gripper_open"])       # jaws fully open: they hide less
        return Result(True, f"back where survey picture {k} was taken{note}; follow the object "
                      "in the picture from here", tr.where()["xyz"])

    def do(self, act, a):
        tr = self.tr
        if act == "go_seen":
            return self.go_seen(a["picture"])
        if act in SP.ACTIONS:
            return self.side.do(act, a)
        if act in SH.ACTIONS:
            return SH.do(self, act, a)
        if act in LP.ACTIONS:
            return self.large.do(act, a)
        if act in FO.ACTIONS:
            return self.folder.do(act, a)
        if act in OD.ACTIONS:
            return self.door.do(act, a)
        if getattr(self, "retilt_now", False):
            self.retilt_now = False
            if act == "centre":
                a["across_cm"] = a["along_cm"] = 0.0
            r = self.retilt_here()
            if r is not None:
                return r
            if act == "centre":                        # the angle already suits: centred
                return Result(True, "already centred, and the wrist angle suits this spot: "
                              "approach or grasp", tr.where()["xyz"])
        if act in ("move_rel", "look"):
            self.need_check = False
        if act in ("move_to", "move_rel"):
            if act == "move_to":
                self.seen_tilt = False                 # move_to picks the angle for its spot
            if act == "move_rel":
                p = rel_target(np.array(tr.where()["xyz"]), a["turn_deg"], a["out_cm"], a["up_cm"])
            else:
                p = from_cyl(a["angle_deg"], a["out_cm"], a["up_cm"], self.table_z)
            if self.level_phase():                   # finding the place: the demo's height and tilt
                dd = self.mark_demo()
                p[2] = self.mark_z(p[0], p[1])
                r = tr.move_to(*p)
                if not r.ok:
                    return r
                o = tr.orient(dd["tilt_deg"])
                if tr.joints()[1] < tr.s["gripper_open"] - 5:   # jaws fully open: they hide less
                    tr.set_gripper(tr.s["gripper_open"])
                return Result(True, f"at the {self.focus[0]} demo's height ({dd['up_cm']:.0f} cm up) and tilt "
                              f"({dd['tilt_deg']:.0f} deg)" + ("" if o.ok else f"; tilt not reached: {o.reason}"),
                              tr.where()["xyz"])
            keep = tr.signed_tilt()                  # the direction before the move
            if "tilt_deg" in a:
                self.explicit_tilt_step = self.step_no      # the model chose this tilt itself
            r = tr.move_to(*p)
            if not r.ok:
                return r
            if self.tilt_demo() and "tilt_deg" not in a:
                return Result(True, self.hold_place_tilt(), tr.where()["xyz"])
            if "tilt_deg" in a:                      # the model chose the direction
                o = tr.orient(a["tilt_deg"])
                if not o.ok:
                    return Result(True, f"moved, but {o.reason}", tr.where()["xyz"])
                return Result(True, "", tr.where()["xyz"])
            if act == "move_rel":                    # fine move: keep the direction if it still works
                o = tr.orient(keep)
                if o.ok:
                    q = tr.joints()[0]
                    k, ax = tr._axis(q)
                    if tr._graspable(q, ax, k):
                        return Result(True, "", tr.where()["xyz"])
            t, q_t = tr.auto_tilt()                  # the direction closest to straight down that works
            if t is None:
                return Result(True, "moved, but no gripper direction here leaves room to grasp (the "
                                    "arm is near the end of its range); try a spot a little further "
                                    "from the base or higher", tr.where()["xyz"])
            o = tr.orient(t, q_end=q_t)
            if not o.ok:
                return Result(True, f"moved, but {o.reason}", tr.where()["xyz"])
            self.tilt_r = math.hypot(*tr.where()["xyz"][:2]); self.tilt_z = tr.where()["xyz"][2]
            how = (f"{t} deg from straight down" + (", tipped back toward the base" if t < 0 else "")
                   ).replace(f"{t} deg", f"{abs(t)} deg")
            note = (f"gripper direction changed to {how} (the old one no longer works here)"
                    if act == "move_rel" and abs(t - keep) > 3 else
                    f"gripper pointing {how}" if act == "move_to" else "")
            return Result(True, note, tr.where()["xyz"])
        if act == "approach":
            return tr.approach(a["forward_cm"] / 100)
        if act == "nudge":
            p0 = np.array(tr.where()["xyz"])
            r = tr.nudge(a["across_cm"] / 100, a["along_cm"] / 100)
            if r.ok:
                t = self.short_move_text(p0, math.hypot(a["across_cm"], a["along_cm"]))
                if t:
                    return Result(True, (r.reason + t).lstrip("; "), r.position)
            return r
        if act == "centre":
            v, why = self.centre_plan
            a["across_cm"], a["along_cm"] = round(float(v[0]), 2), round(float(v[1]), 2)
            if self.level_phase():                   # keep the drop demo's height and tilt
                q = tr.joints()[0]
                ac, al = tr.jaw_axes(q)
                d = ac * v[0] / 100 + al * v[1] / 100
                d[2] = 0.0                           # level: no up or down
                p = np.array(tr.where()["xyz"]) + d
                md = self.mark_demo()
                p[2] = self.mark_z(p[0], p[1])
                r = tr.move_to(*p)
                if r.ok:
                    tr.orient(md["tilt_deg"])
                note = (f"nudged across {v[0]:+.1f} cm, along {v[1]:+.1f} cm, kept level at the "
                        f"{self.focus[0]} demo's height ({why})")
                return Result(r.ok, note if r.ok else f"{note}: {r.reason}", tr.where()["xyz"])
            p0 = np.array(tr.where()["xyz"])
            r = tr.nudge(v[0] / 100, v[1] / 100)
            note = f"nudged across {v[0]:+.1f} cm, along {v[1]:+.1f} cm ({why})"
            if r.ok:
                note += self.short_move_text(p0, math.hypot(v[0], v[1]))
            return Result(r.ok, note if r.ok else f"{note}: {r.reason}", r.position)
        if act == "rotate":
            return tr.rotate(a["deg"])
        if act == "open":
            tr.set_gripper(tr.s["gripper_open"])
            return Result(True, f"jaws open (gripper {tr.joints()[1]:.0f}), as in the demo",
                          tr.where()["xyz"])
        if act == "grasp":
            # within grasp_near_cm only (check()): go all the way to where the demo closed;
            # a touch does not stop it, the servo-load stop still does
            r = tr.grasp(watch_touch=False)
            if r.ok or "closed on nothing" in r.reason or "slipped" in r.reason:
                self.n_pick += 1
            return r
        if act == "place" and self.demos.get("place"):
            return self.place_demo()
        if act == "place":
            self.n_place += 1
            p = from_cyl(a["angle_deg"], a["out_cm"], 0, self.table_z)
            return tr.place(p[0], p[1])
        if act in ("mark_drop", "mark_rub", "mark_place") and self.mark_demo():
            kind = act[5:]
            x, y, z = tr.where()["xyz"]

            # exactly here: the demo's height is the right one, and the arm was just here
            setattr(self, kind + "_spot", (x, y, z, tr.signed_tilt(), tr.joints()[0].copy()))
            self.spot_demo[kind] = self.focus[1]
            self.focus = None                          # next: another place, or the pick
            self.shifts.nudge_obs = []                 # measured on the bin, at another distance
            for k in ("across", "along"):
                self.shifts.samples.pop(k, None)
            note = ""
            t, q_t = tr.auto_tilt()                    # the wrist back for picking
            if t is not None and abs(t - tr.signed_tilt()) > 3:
                o = tr.orient(t, q_end=q_t)
                note = (f"; wrist set back for picking ({abs(t)} deg from straight down)" if o.ok
                        else f"; wrist not set back ({o.reason})")
            self.tilt_r = math.hypot(*tr.where()["xyz"][:2]); self.tilt_z = tr.where()["xyz"][2]
            spot = getattr(self, kind + "_spot")
            after = {"drop": "\"drop\" (no args) goes back here and lets go",
                     "place": "\"place\" (no args, with held_px) goes back here, corrects for where "
                              "the object sits in the jaws and lets go",
                     "rub": "\"rub\" (no args, holding the tool) goes back here and rubs"}[kind]
            return Result(True, f"{kind} spot saved here: " + cyl_text(spot[:3], self.table_z)
                          + note + f". After the grasp, {after}. Name the next demo you work on.",
                          tr.where()["xyz"])
        if act == "push":
            d = self.act_demo(("push",))
            return PU.push(tr, PU.push_cm(d) / 100)
        if act == "rub":
            d = self.demos["rub"][self.spot_demo["rub"]]
            x, y, z, tilt = self.rub_spot[:4]
            r = self.back_to_spot(self.rub_spot, "rub")
            if not r.ok:
                return r
            r = RB.rub(tr, (x, y, z), tilt, self.table_z + d["contact_up_cm"] / 100,
                       d.get("stroke_cm", 3.0) / 100, int(d.get("strokes", 4)))
            return Result(r.ok, r.reason.split(" at ")[0] + " at the demo's contact height"
                          + (" (" + r.reason.split(" (", 1)[1] if " (" in r.reason else ""), r.position)
        if act == "mark_drop":
            x, y, z = tr.where()["xyz"]
            low = self.drop_height(x, y)
            if low is None:
                return Result(False, "not over the recorded area here", tr.where()["xyz"])
            self.drop_spot = (x, y, max(z, low), tr.signed_tilt())
            raised = z < low - 0.002
            return Result(True, "drop spot saved here: " + cyl_text(self.drop_spot[:3], self.table_z)
                          + (f" (raised to {round((low - self.table_z) * 100, 1)} cm up, above the rim)"
                             if raised else "")
                          + ". Later, \"drop\" without arguments brings the held object back here.",
                          tr.where()["xyz"])
        if act == "drop":
            self.n_place += 1
            if "angle_deg" not in a:                   # the marked spot: exact position and tilt
                r = self.back_to_spot(self.drop_spot, "drop")
                if not r.ok:
                    return r
                o = Result(True, "", tr.where()["xyz"])
                if self.demos.get("drop"):             # the container cannot be seen now: let go at once
                    tr.set_gripper(tr.s["gripper_open"])
                    x2, y2, z2 = tr.where()["xyz"]
                    tr.move_to(x2, y2, z2 + 0.03)
                    self.held = False
                    return Result(True, "at the marked drop spot" + ("" if o.ok else
                                  f" (direction not restored: {o.reason})") + ": jaws opened, lifted "
                                  "3 cm. The object was let go over the marked spot: that counts as "
                                  "done for a drop, even if it lies off-centre or on the rim. If the "
                                  "task asked for nothing more, finish with done now; do not pick it "
                                  "up again to tidy it.",
                                  tr.where()["xyz"])
                self.need_check = False                # the held object hides the view: release
                return Result(True, "at the marked drop spot, still holding"
                              + ("" if o.ok else f" (direction not restored: {o.reason})")
                              + ". Release when ready.", tr.where()["xyz"])
            x, y, _ = from_cyl(a["angle_deg"], a["out_cm"], 0, self.table_z)
            h = self.drop_height(x, y)
            if h is None:
                return Result(False, "not over the recorded area there", tr.where()["xyz"])
            self.need_check = True
            # drop_cm above the recorded surface at that spot (over a bin: above its rim);
            # stop there still holding: the model checks the picture, centres, then releases
            r = tr.move_to(x, y, h)
            if not r.ok:
                return r
            return Result(True, "above that spot at drop height, still holding. Check in the "
                                "picture whether the container's opening is right under the held "
                                "object; correct with move_rel (up_cm = 0), then release",
                          tr.where()["xyz"])
        if act == "release":
            tr.set_gripper(tr.s["gripper_open"])
            x2, y2, z2 = tr.where()["xyz"]
            tr.move_to(x2, y2, z2 + 0.03)              # lift clear of the container
            return Result(True, "jaws opened, lifted 3 cm; check the picture to see where the "
                                "object went", tr.where()["xyz"])
        if act == "survey":
            tr.reset_roll()
            return self.survey()
        if act == "review_survey":
            return self.review_survey()
        if act == "look":
            tr.reset_roll()
            if "angle_deg" not in a:
                return self.look_here()
            try:
                return self.look(float(a["angle_deg"]))
            except (TypeError, ValueError):
                return Result(False, "angle_deg must be a number", tr.where()["xyz"])
        if act == "done":
            return Result(True, "", [])

    # .................................................................. the job
    def run(self):
        a = self.a
        if a.no_robot:
            self.cam = StillCamera(a.still)
            self.tr.sim_q = np.array(self.tr.ready_q, float)    # pretend to be at the ready pose
        else:
            from record_demos import Camera, CAMERA
            self.cam = Camera(a.camera or CAMERA)
            self.tr.connect()
            print("Connected. Moving to the ready pose.")
            print(" ", self.tr.ready())
        final, stop = None, ""
        try:
            self.survey()
            while final is None:
                final = self.step()
        except VLMError as e:
            stop = str(e)
            print("Stopped:", stop)
        except KeyboardInterrupt:
            stop = "stopped by hand (Ctrl+C)"
            print("\nStopped.")
        finally:
            summary = {"task": a.task, "profile": self.profile_name, "model": self.profile["model"],
                       "example": a.example, "model_says": final, "stopped": stop,
                       "steps": self.step_no, "model_calls": self.client.calls,
                       "cached_replies": self.client.cached, "pick_attempts": self.n_pick,
                       "place_attempts": self.n_place, "seconds": round(time.time() - self.t0, 1),
                       "action_counts": getattr(self, "counts", {}),
                       "task_demos": sorted(getattr(self, "task_demos", None) or []),
                       "last_notes": getattr(self, "notes", ""),
                       "outcome_by_person": None}
            json.dump(summary, open(os.path.join(self.dir, "summary.json"), "w"), indent=1)
            self.log.close()
            if not a.keep_requests:              # the request pages are for watching the run live
                shutil.rmtree(os.path.join(self.dir, "requests"), ignore_errors=True)
            print(f"\nSaved to {self.dir}. Model says: {final and final.get('args')}  "
                  f"({self.client.calls} model calls, {self.client.cached} from the cache)")
            print('Fill in "outcome_by_person" in summary.json with what really happened.')
            if not a.no_robot:
                print(" ", self.tr.home())
                self.tr.disconnect()
            self.cam.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", help="the job, in plain words")
    ap.add_argument("--example", help="a demo folder (record_demos.py) to show as a worked example")
    ap.add_argument("--profile", help="model profile in vlm_config.json (default: its 'active')")
    ap.add_argument("--config", default=os.path.join(HERE, "vlm_config.json"))
    ap.add_argument("--no-robot", action="store_true", help="no arm: test the model calls only")
    ap.add_argument("--keep-requests", action="store_true",
                    help="keep runs/run_XXX/requests/ (each request as a web page) after the run; "
                         "by default it is deleted at the end")
    ap.add_argument("--still", help="with --no-robot: the picture to use as the camera")
    ap.add_argument("--replay", action="store_true", help="answer only from the cache (no model calls)")
    ap.add_argument("--camera", help="wrist camera path (default as in record_demos.py)")
    ap.add_argument("--no-drop", action="store_true",
                    help="ignore drop_demo.json (teach_drop.py): pick only, no bin")
    ap.add_argument("--show-box", metavar="IMAGE", help="draw the green box on IMAGE and save it as box_check.jpg")
    a = ap.parse_args()
    if a.show_box:
        _, _, run_cfg = load_config(a.config, a.profile)
        img = cv2.imread(a.show_box)
        if img is None:
            sys.exit(f"cannot read {a.show_box}")
        cv2.imwrite("box_check.jpg", draw_box(img, run_cfg["target_box"]))
        print("Saved box_check.jpg. Adjust \"target_box\" in vlm_config.json (x0, y0, x1, y1 as "
              "fractions of the picture) until the box sits where the cube is just before a good pick.")
        return
    if not a.task:
        ap.error("--task is required")
    Agent(a).run()


if __name__ == "__main__":
    main()

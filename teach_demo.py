#!/usr/bin/env python3
"""Teach one demo: what an object looks like from the wrist camera just before an action,
with a box drawn around it. Saved in demos/ as <action>_demo_<object>.json + pictures.
agent.py loads every demo in demos/ and shows them to the model by name.

Two kinds of demo:

  Act on sight (the robot goes to the start pose by itself; motors stay on):
    pick  - jaws open; you put the object in front of them; the robot runs the normal
            grasp (forward to the floor stop, close, back out, lift) to check it works.
    push  - jaws closed; the jaw tips start --distance straight above the table (+1 cm); you put
            the button under them; the robot pushes --push-cm straight DOWN (less if it meets
            resistance) and goes back up.
    place - stacking-style placing, all done by the robot so its own sag is in the demo:
            1) you put a block in the jaws; the robot sets it on the table (the target);
            2) you put a second block in the jaws (the held picture); the robot sets it on
               the target: forward to the release point, open, back out; you confirm;
            3) you take the top block off; the place picture is taken from the start pose.
            The release point is --size-cm (target height) + the grasp height + --gap-cm
            above the surface. At run time the target is lined up like a pick, marked, and
            after the pick the same place motion is made from the marked pose.
    The start pose is --distance cm back along the gripper from where the action ends.
    A small object: a small distance (2 cm); a large one: further back (5 cm).

  Mark first, act later (you hold the arm; it goes limp, the jaws stay powered):
    drop  - jaws open; hold the gripper above the container's opening where it should let
            go. The robot later finds the container at this height and tilt, marks it, and
            after a pick goes back and lets go there.
    sidepick - a tall object (a bottle) taken from the side, lined up from above: the robot
            points as near straight down as it can with the jaws --above-cm above the surface;
            you stand the object under the jaw tips and the picture is taken. Then it backs
            off --distance toward the base (still high), goes down to --height-cm there,
            turns the gripper near level, goes straight in --distance (level), closes slowly
            and lifts --lift-cm. A near-level gripper is only reachable far out: put the
            object about 28 cm or more from the base (--out, default 30).
    largepick - a large object (a loaf): the robot goes above the grip point (--angle, --out),
            --view-cm up, pointing down; you put the object under the jaws; it goes back to the
            view pose (--view-back cm closer to the base, tilted --view-tilt toward it) and takes
            the picture; then the maneuver:
            over it, straight down to --grip-cm above the surface, close firmly, straight up.
    fold  - a towel, folded by carrying one corner onto another. The robot goes above a spot
            (--angle, --out), pointing down; you lay the towel flat with one corner under the jaws;
            it takes the picture from the view pose (as largepick), then pinches the corner at
            --grip-cm and lifts it --lift-cm. One demo serves every corner; how the towel is
            carried (--release-cm, --arc-max-cm) is saved with it.
    opendoor - a door hinged at its bottom edge with a level handle bar (a toy oven). The robot
            goes to where it will grip (--angle, --out, --handle-cm up), near level, wrist turned
            90 deg; you put the closed oven there with the handle between the open jaws, its front
            facing the robot's base, and correct the height by eye; the robot backs off, takes the
            picture from the view pose, then does the whole motion: --ahead-cm in, close, down and
            back about the hinge (--hinge-cm up) to --open-deg, hold --hold-s, let go, back off.
    rub   - done by the robot: you put the tool (the duster) in the jaws, held as the pick will
            grip it; the robot goes --look-cm above the spot (--angle, --out), lowers the tool
            until it touches, rubs --strokes times +-(--stroke-cm) there, goes back up; you take
            the tool out and the picture of the rubbed area is taken. Later the robot marks
            the place, picks the tool, goes back, lowers to that height and rubs the same way.

    python3 teach_demo.py --action pick --object cube --distance 3
    python3 teach_demo.py --action push --object button --distance 3 --push-cm 4
    python3 teach_demo.py --action drop --object bin
    python3 teach_demo.py --action place --object cube --distance 4
    python3 teach_demo.py --action sidepick --object pepper --above-cm 18 --height-cm 10.5
    python3 teach_demo.py --action largepick --object bread --view-cm 17 --view-tilt 30 --view-back 4 --grip-cm 1
    python3 teach_demo.py --action fold --object towel --out 27 --view-cm 20 --view-tilt 39 --view-back 0 --grip-cm 0
    python3 teach_demo.py --action opendoor --object oven --out 34 --handle-cm 14.5 --hinge-cm 2.5
    python3 teach_demo.py --action rub --object whiteboard --stroke-cm 3 --strokes 4 --look-cm 15
    python3 teach_demo.py --action pick --object cube --box-only   # redraw the box only
"""
import argparse, base64, json, math, os, re, sys, time
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
DEMOS = os.path.join(HERE, "demos")
COLORS = {"pick": ((0, 255, 0), "#00c000", "pick here"), "push": ((0, 255, 0), "#00c000", "push here"),
          "sidepick": ((0, 255, 0), "#00c000", "side pick here"),
          "largepick": ((0, 255, 0), "#00c000", "large pick here"),
          "fold": ((0, 255, 0), "#00c000", "corner here"),
          "opendoor": ((0, 255, 0), "#00c000", "handle here"),
          "drop": ((0, 165, 255), "#ffa500", "drop here"), "rub": ((255, 128, 0), "#0080ff", "rub here"),
          "place": ((255, 255, 0), "#00e0e0", "place here"), "held": ((255, 0, 255), "#ff00ff", "held like this")}
WHAT = {"pick": "the OBJECT", "push": "the BUTTON (the part to press)",
        "sidepick": "the OBJECT (where the jaws close on it)",
        "largepick": "the whole OBJECT",
        "opendoor": "the whole HANDLE BAR",
        "fold": "the END of the corner (tip inside, box middle where the jaws gripped)",
        "drop": "the container's OPENING", "rub": "the AREA to rub",
        "place": "the TARGET to place on (e.g. the block below)", "held": "the HELD OBJECT in the jaws"}


def paths(action, obj):
    base = os.path.join(DEMOS, f"{action}_demo_{obj}")
    return base + ".json", base + ".jpg", base + "_after.jpg", base + "_box.jpg"


def draw_box_window(img, action):
    """Show img in a window; the user drags a box. Returns [x0, y0, x1, y1] as fractions
    of the picture, or None if cancelled (Esc or closing the window)."""
    import tkinter as tk
    h, w = img.shape[:2]
    ok, png = cv2.imencode(".png", img)
    root = tk.Tk()
    root.title(f"Drag a box around {WHAT[action]}, then press Enter (Esc = cancel)")
    photo = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
    cv = tk.Canvas(root, width=w, height=h, cursor="crosshair", highlightthickness=0)
    cv.pack()
    cv.create_image(0, 0, image=photo, anchor="nw")
    tk.Label(root, text=f"Drag a box around {WHAT[action]}. Enter = save, Esc = cancel. "
                        "Drag again to redo.").pack()
    st = {"start": None, "rect": None, "box": None, "result": None}
    colour = COLORS[action][1]

    def press(e):
        st["start"] = (e.x, e.y)
        if st["rect"]:
            cv.delete(st["rect"])
        st["rect"] = cv.create_rectangle(e.x, e.y, e.x, e.y, outline=colour, width=2)

    def drag(e):
        if st["start"]:
            x0, y0 = st["start"]
            cv.coords(st["rect"], x0, y0, e.x, e.y)

    def release(e):
        if st["start"]:
            x0, y0 = st["start"]
            x1, y1 = min(max(e.x, 0), w), min(max(e.y, 0), h)
            st["box"] = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    def enter(e):
        b = st["box"]
        if b and b[2] - b[0] > 3 and b[3] - b[1] > 3:
            st["result"] = [round(b[0] / w, 3), round(b[1] / h, 3), round(b[2] / w, 3), round(b[3] / h, 3)]
            root.destroy()

    cv.bind("<ButtonPress-1>", press)
    cv.bind("<B1-Motion>", drag)
    cv.bind("<ButtonRelease-1>", release)
    root.bind("<Return>", enter)
    root.bind("<KP_Enter>", enter)
    root.bind("<Escape>", lambda e: root.destroy())
    root.focus_force()
    root.mainloop()
    return st["result"]


def ask_box(action, obj, held=False):
    """Draw the demo's box on its picture; with held=True (place demos) the held box on
    the held picture."""
    pj, jpg, _, boxjpg = paths(action, obj)
    key = "box"
    if held:
        jpg, boxjpg, key, action = jpg[:-4] + "_held.jpg", boxjpg[:-8] + "_held_box.jpg", "held_box", "held"
    img = cv2.imread(jpg)
    if img is None or not os.path.exists(pj):
        sys.exit(f"No {os.path.basename(pj)} yet: teach it first (without --box-only).")
    print(f"\nDrag a box around {WHAT[action]} in the window, then press Enter.")
    try:
        box = draw_box_window(img, action)
    except Exception as e:                         # no display, or no tkinter
        print(f"No window could be opened ({e}).")
        box = None
        while box is None:
            s = input("Type the box as fractions of the picture: x0 y0 x1 y1 (0 0 = top left), "
                      "or press Enter to stop: ").strip()
            if not s:
                break
            try:
                v = [float(t) for t in s.replace(",", " ").split()]
                if len(v) == 4 and 0 <= v[0] < v[2] <= 1 and 0 <= v[1] < v[3] <= 1:
                    box = [round(t, 3) for t in v]
                else:
                    print("Four numbers between 0 and 1, with x0 < x1 and y0 < y1.")
            except ValueError:
                print("Four numbers, please.")
    if box is None:
        print(f"No box saved. Draw it later: python3 teach_demo.py --action "
              f"{'place' if held else action} --object {obj} --box-only")
        return
    d = json.load(open(pj))
    d[key] = box
    json.dump(d, open(pj, "w"), indent=2)
    h, w = img.shape[:2]
    check = img.copy()
    cv2.rectangle(check, (int(box[0] * w), int(box[1] * h)), (int(box[2] * w), int(box[3] * h)),
                  COLORS[action][0], 2)
    cv2.imwrite(boxjpg, check)
    print(f"Saved the box {box} in {os.path.relpath(pj, HERE)} ({os.path.relpath(boxjpg, HERE)} shows it).")


def yes(question):
    while True:
        s = input(question + " [y/n] ").strip().lower()
        if s in ("y", "yes"):
            return True
        if s in ("n", "no"):
            return False


def connect():
    sys.path.insert(0, HERE)
    from translator import Translator, ARM
    from record_demos import Camera, CAMERA
    from agent import table_height, from_cyl
    tr = Translator()
    tr.connect()
    return tr, ARM, Camera(CAMERA), table_height(tr), from_cyl


def start_pose(tr, from_cyl, table_z, angle, out, ahead, end_height):
    """Go above (angle, out), point as close to straight down as works there, and stand
    so that the point end_height (m) above the recorded surface is `ahead` (m) away along
    the gripper. Returns None or the reason it could not."""
    import numpy as np
    x, y, _ = from_cyl(angle, out, 0, table_z)
    f = tr.floor_z(x, y)
    if f is None:
        return f"angle {angle:+.0f} deg, {out:.0f} cm out is not in the recorded workspace"
    r = tr.move_to(x, y, f + end_height + ahead + 0.02)
    if not r.ok:
        return r.reason
    t, q_t = tr.auto_tilt()
    if t is not None:
        tr.orient(t, q_end=q_t)
    d, reached = tr.depth_to(end_height)
    if not reached:
        return "the surface is out of reach along the gripper from here"
    q = tr.joints()[0]
    p = tr.fk(q)[:3, 3]
    k, a = tr._axis(q)
    plan, why = tr._axis_line(q, p + a * (d - ahead), a, k)
    if plan is None:
        return why
    why = tr._execute(np.array(plan), speed=0.015)
    if why:
        return why
    d2, _ = tr.depth_to(end_height)
    print(f"At the start pose: {d2*100:.1f} cm back along the gripper from where the "
          f"{'grasp' if end_height == tr.s['grasp_height'] else 'action'} ends, tilted "
          f"{tr.signed_tilt():.0f} deg from straight down.")
    return None


def push_start(tr, from_cyl, table_z, angle, out, dist):
    """Start pose for a push: the jaw tips dist (m) straight above the point 1 cm over the
    recorded surface at (angle, out), the gripper as near straight down as works there.
    None or the reason it could not."""
    x, y, _ = from_cyl(angle, out, 0, table_z)
    f = tr.floor_z(x, y)
    if f is None:
        return f"angle {angle:+.0f} deg, {out:.0f} cm out is not in the recorded workspace"
    r = tr.move_to(x, y, f + 0.01 + dist)
    if not r.ok:
        return r.reason
    t, q_t = tr.auto_tilt()
    if t is not None:
        o = tr.orient(t, q_end=q_t)
        if not o.ok:
            return o.reason
    print(f"At the start pose: jaw tips {dist*100:.1f} cm above the point 1 cm over the surface, "
          f"gripper {tr.signed_tilt():.0f} deg from straight down.")
    return None


def go_rest(tr, cam=None):
    """Return to the rest pose under power, then let go of the motors."""
    if cam is not None:
        cam.close()
    print("Returning to rest ...")
    try:
        print("  ->", tr.home().reason)
    except Exception as e:
        print(f"  could not return to rest ({e}): hold the arm, it goes limp now.")
        input("Press Enter when you are holding the arm...")
    tr.robot.disconnect()


def teach_on_sight(a):
    tr, ARM, cam, table_z, from_cyl = connect()
    pj, jpg, after, _ = paths(a.action, a.object)
    end_h = tr.s["grasp_height"] if a.action == "pick" else 0.01     # push: start pose as before
    if a.action == "pick":
        print("Opening the jaws.")
        tr.set_gripper(tr.s["gripper_open"])
    else:
        print("Closing the jaws (a push is made with closed jaws).")
        tr.set_gripper(tr.s["gripper_closed"])
    # a long start distance: look that far along the gripper for the surface (default 12 cm)
    tr.s["grasp_seek_max"] = max(tr.s["grasp_seek_max"], a.distance / 100 + 0.05)
    print(f"Going to the start pose (angle {a.angle:+.0f} deg, {a.out:.0f} cm out) ...")
    if a.action == "push":
        why = push_start(tr, from_cyl, table_z, a.angle, a.out, a.distance / 100)
    else:
        why = start_pose(tr, from_cyl, table_z, a.angle, a.out, a.distance / 100, end_h)
    if why:
        go_rest(tr, cam)
        sys.exit(f"Could not reach the start pose: {why}. Try another --angle/--out.")
    input(f"\nPut {a.object} {'under' if a.action == 'push' else 'in front of'} the jaws, where the {a.action} should "
          f"{'close on it' if a.action == 'pick' else 'press it'}. Press Enter to take the picture.")
    img = cam.fresh()
    tilt = tr.signed_tilt()
    print(f"Running the {a.action} ...")
    if a.action == "pick":
        r = tr.grasp(watch_touch=False)
    else:
        import actions_push
        r = actions_push.push(tr, a.push_cm / 100)
    print("  ->", r.reason)
    held = tr.joints()[1]
    after_img = cam.fresh()
    ok = yes(f"Did it {'pick up' if a.action == 'pick' else 'press'} {a.object} properly?")
    if a.action == "pick":
        input("The jaws will open: hold the object, then press Enter.")
        tr.set_gripper(tr.s["gripper_open"])
    go_rest(tr, cam)
    if not ok:
        sys.exit("Nothing saved. Adjust --distance (or the object's placement) and try again.")
    os.makedirs(DEMOS, exist_ok=True)
    cv2.imwrite(jpg, img)
    cv2.imwrite(after, after_img)
    old = json.load(open(pj)) if os.path.exists(pj) else {}
    d = {"action": a.action, "object": a.object, "box": old.get("box"),
         "distance_cm": a.distance, "tilt_deg": round(float(tilt), 1)}
    if a.action == "pick":
        d["held_reading"] = round(float(held), 1)
    else:
        d["push_cm"] = a.push_cm
    d["taught_at"] = {"angle_deg": a.angle, "out_cm": a.out}   # the spot, to teach it again
    json.dump(d, open(pj, "w"), indent=2)
    print(f"Saved {os.path.relpath(pj, HERE)} and its pictures.")
    ask_box(a.action, a.object)


def teach_sidepick(a):
    """Side pick, lined up from above: the picture is taken pointing straight down from
    --above-cm; then the fixed side motion (back --distance toward the base, turn near level,
    down to --height-cm, straight in, close slowly, lift --lift-cm)."""
    import actions_sidepick
    tr, ARM, cam, table_z, from_cyl = connect()
    pj, jpg, after, _ = paths("sidepick", a.object)
    print("Opening the jaws.")
    tr.set_gripper(tr.s["gripper_open"])
    x, y, _ = from_cyl(a.angle, a.out, 0, table_z)
    f = tr.floor_z(x, y)
    if f is None:
        go_rest(tr, cam)
        sys.exit(f"angle {a.angle:+.0f} deg, {a.out:.0f} cm out is not in the recorded workspace.")
    print(f"Going above the spot (angle {a.angle:+.0f} deg, {a.out:.0f} cm out, jaws "
          f"{a.above_cm:.0f} cm up, pointing as near straight down as works) ...")
    r = tr.move_to(x, y, f + a.above_cm / 100)
    o = r
    if r.ok:                                       # as near straight down as works here
        t, q_t = tr.auto_tilt()
        o = tr.orient(t, q_end=q_t) if t is not None else tr.orient(0)
    if not r.ok or not o.ok:
        go_rest(tr, cam)
        sys.exit(f"Could not reach the above pose: {r.reason if not r.ok else o.reason}. Try "
                 "another --angle/--out or a lower --above-cm.")
    input(f"\nStand {a.object} under the jaws, its middle right under the jaw tips (look from the "
          "side and from the front). Press Enter to take the picture.")
    img = cam.fresh()
    above_tilt = actions_sidepick.arm_tilt(tr)
    d = {"distance_cm": a.distance, "height_cm": a.height_cm, "lift_cm": a.lift_cm}
    print("Running the side pick (back, down, turn near level, in, close, lift) ...")
    r = actions_sidepick.side_motion(tr, table_z, d)
    print("  ->", r.reason)
    tilt = actions_sidepick.arm_tilt(tr)
    held = tr.joints()[1]
    after_img = cam.fresh()
    ok = yes(f"Did it pick up {a.object} properly?")
    input("The jaws will open: hold the object, then press Enter.")
    tr.set_gripper(tr.s["gripper_open"])
    go_rest(tr, cam)
    if not ok:
        sys.exit("Nothing saved. Adjust --height-cm, --distance or the object's placement and try again.")
    os.makedirs(DEMOS, exist_ok=True)
    cv2.imwrite(jpg, img)
    cv2.imwrite(after, after_img)
    old = json.load(open(pj)) if os.path.exists(pj) else {}
    box = old.get("box") if old.get("above_cm") is not None else None   # an old side picture's box does not fit
    d = {"action": "sidepick", "object": a.object, "box": box, "above_cm": a.above_cm,
         "above_tilt_deg": round(float(above_tilt), 1),
         "distance_cm": a.distance, "height_cm": a.height_cm, "lift_cm": a.lift_cm,
         "tilt_deg": round(float(tilt), 1), "held_reading": round(float(held), 1)}
    d["taught_at"] = {"angle_deg": a.angle, "out_cm": a.out}   # the spot, to teach it again
    json.dump(d, open(pj, "w"), indent=2)
    print(f"Saved {os.path.relpath(pj, HERE)} and its pictures.")
    ask_box("sidepick", a.object)


def teach_largepick(a):
    """Large pick: above the grip point (pointing down) you place the object under the jaws;
    the picture is taken from the view pose (--view-cm up, tilted --view-tilt toward the grip
    point); then the maneuver: over the grip point, straight down to --grip-cm, close, up."""
    import actions_largepick as LP
    tr, ARM, cam, table_z, from_cyl = connect()
    pj, jpg, after, _ = paths("largepick", a.object)
    d = {"view_cm": a.view_cm, "view_tilt_deg": a.view_tilt, "view_back_cm": a.view_back,
         "grip_cm": a.grip_cm}
    print("Opening the jaws.")
    tr.set_gripper(tr.s["gripper_open"])
    x, y, _ = from_cyl(a.angle, a.out, 0, table_z)
    f = tr.floor_z(x, y)
    if f is None:
        go_rest(tr, cam)
        sys.exit(f"angle {a.angle:+.0f} deg, {a.out:.0f} cm out is not in the recorded workspace.")
    print(f"Going above the grip point (angle {a.angle:+.0f} deg, {a.out:.0f} cm out, {a.view_cm:.0f} cm "
          "up, pointing as near straight down as works) ...")
    r = tr.move_to(x, y, f + a.view_cm / 100)
    o = r
    if r.ok:                                       # as near straight down as works here
        from arm_geometry import point
        for t_ in (0, 10, 20, 30, 40, 50):
            o = point(tr, t_)
            if o.ok:
                break
    if not r.ok or not o.ok:
        go_rest(tr, cam)
        sys.exit(f"Could not get above the grip point: {r.reason if not r.ok else o.reason}. Try "
                 "another --angle/--out.")
    print(f"  over the grip point, gripper {tr.signed_tilt():.0f} deg from straight down")
    input(f"\nPut {a.object} right under the jaws, its middle under the jaw tips (look from the side "
          "and from the front). Press Enter.")
    print(f"Going to the view pose ({a.view_cm:.0f} cm up, tilted {a.view_tilt:.0f} deg toward it) ...")
    why = LP.view_pose(tr, table_z, d, x, y, shifts=(0,))   # exactly here: the object is placed
    if why:
        go_rest(tr, cam)
        sys.exit(f"Could not reach the view pose: {why}. Try another --view-tilt or --view-back, or "
                 "another --out.")
    if not yes("Is the whole object in the camera's view (check the camera window or picture)?"):
        go_rest(tr, cam)
        sys.exit("Nothing saved. Try a larger --view-tilt or --view-back, or a larger --view-cm.")
    img = cam.fresh()
    print("Running the large pick (over it, down, close, up) ...")
    r = LP.maneuver(tr, table_z, d)
    print("  ->", r.reason)
    held = tr.joints()[1]
    after_img = cam.fresh()
    ok = yes(f"Did it pick up {a.object} properly?")
    input("The jaws will open: hold the object, then press Enter.")
    tr.set_gripper(tr.s["gripper_open"])
    go_rest(tr, cam)
    if not ok:
        sys.exit("Nothing saved. Adjust --grip-cm, --view-tilt or the object's placement and try again.")
    os.makedirs(DEMOS, exist_ok=True)
    cv2.imwrite(jpg, img)
    cv2.imwrite(after, after_img)
    old = json.load(open(pj)) if os.path.exists(pj) else {}
    d.update({"action": "largepick", "object": a.object, "box": old.get("box"),
              "held_reading": round(float(held), 1)})
    d["taught_at"] = {"angle_deg": a.angle, "out_cm": a.out}   # the spot, to teach it again
    json.dump(d, open(pj, "w"), indent=2)
    print(f"Saved {os.path.relpath(pj, HERE)} and its pictures.")
    ask_box("largepick", a.object)


def teach_fold(a):
    """Fold: above the spot you lay the towel with one corner under the jaws; the picture is
    taken from the view pose; then the pinch: straight down, close, lift. The carrying itself
    needs no teaching: at run time it goes from one corner to the other."""
    import actions_fold as FO
    import actions_largepick as LP
    from arm_geometry import point
    tr, ARM, cam, table_z, from_cyl = connect()
    pj, jpg, after, _ = paths("fold", a.object)
    d = {"view_cm": a.view_cm, "view_tilt_deg": a.view_tilt, "view_back_cm": a.view_back,
         "grip_cm": a.grip_cm, "lift_cm": a.lift_cm, "release_cm": a.release_cm,
         "arc_max_cm": a.arc_max_cm}
    print("Opening the jaws.")
    tr.set_gripper(tr.s["gripper_open"])
    x, y, _ = from_cyl(a.angle, a.out, 0, table_z)
    f = tr.floor_z(x, y)
    why = FO.too_high(tr, table_z, x, y)
    if why:
        go_rest(tr, cam)
        sys.exit(f"angle {a.angle:+.0f} deg, {a.out:.0f} cm out is {why}: the jaws cannot get down to "
                 "the cloth. Try another --angle/--out.")
    print(f"Going above the spot (angle {a.angle:+.0f} deg, {a.out:.0f} cm out, 6 cm up) ...")
    r = tr.move_to(x, y, f + 0.06)
    o = r
    if r.ok:
        for t_ in FO.TILTS:                         # as near straight down as works here
            o = point(tr, t_)
            if o.ok:
                break
    if not r.ok or not o.ok:
        go_rest(tr, cam)
        sys.exit(f"Could not get above the spot: {r.reason if not r.ok else o.reason}. Try another "
                 "--angle/--out.")
    input(f"\nLay the {a.object} flat with ONE corner under the jaws: the place to pinch, about 1.5 cm in "
          "from the tip, right between the jaw tips. Press Enter.")
    print(f"Going to the view pose ({a.view_cm:.0f} cm up, tilted {a.view_tilt:.0f} deg toward it) ...")
    why = LP.view_pose(tr, table_z, d, x, y, shifts=(0,))
    if why:
        go_rest(tr, cam)
        sys.exit(f"Could not reach the view pose: {why}. Try another --view-tilt, --view-back or --out.")
    if not yes("Is the corner, with its tip, in the camera's view?"):
        go_rest(tr, cam)
        sys.exit("Nothing saved. Try another --view-tilt, --view-back or --view-cm.")
    img = cam.fresh()
    G = LP.grip_point(tr, table_z, d)
    plan, why = FO.pinch_plan(tr, table_z, d, G)
    if plan is None:
        go_rest(tr, cam)
        sys.exit(f"Cannot pinch there: {why}. Try another --out.")
    print("Pinching the corner (over it, down, close, lift) ...")
    r = FO.pinch(tr, d, G, plan)
    print("  ->", r.reason)
    held = tr.joints()[1]
    after_img = cam.fresh()
    ok = yes("Is the corner held firmly between the jaws?")
    input("The jaws will open and let the corner fall. Press Enter.")
    tr.set_gripper(tr.s["gripper_open"])
    go_rest(tr, cam)
    if not ok:
        sys.exit("Nothing saved. Try a lower --grip-cm (0 = the recorded surface), another --out, or lay "
                 "the corner a little further in under the jaws.")
    os.makedirs(DEMOS, exist_ok=True)
    cv2.imwrite(jpg, img)
    cv2.imwrite(after, after_img)
    old = json.load(open(pj)) if os.path.exists(pj) else {}
    d.update({"action": "fold", "object": a.object, "box": old.get("box"),
              "held_reading": round(float(held), 1),
              "taught_at": {"angle_deg": a.angle, "out_cm": a.out}})
    json.dump(d, open(pj, "w"), indent=2)
    print(f"Saved {os.path.relpath(pj, HERE)} and its pictures.")
    ask_box("fold", a.object)


def teach_opendoor(a):
    """Open a door: first to the grip place in the air, where you put the oven's handle between
    the jaws; back; the picture from the view pose; then the whole motion, as at run time."""
    import numpy as np
    import actions_opendoor as OD
    tr, ARM, cam, table_z, from_cyl = connect()
    pj, jpg, after, _ = paths("opendoor", a.object)
    d = {"handle_cm": a.handle_cm, "hinge_cm": a.hinge_cm, "ahead_cm": a.ahead_cm,
         "open_deg": a.open_deg, "hold_s": a.hold_s, "grip_shift_cm": 0.0,
         "turn_deg": a.turn_deg or 0.0,
         "view_cm": a.view_cm, "view_tilt_deg": a.view_tilt, "view_back_cm": a.view_back}

    def stop(why):
        go_rest(tr, cam)
        sys.exit(why)
    print("Opening the jaws.")
    tr.set_gripper(tr.s["gripper_open"])
    x, y, _ = from_cyl(a.angle, a.out, 0, table_z)
    plan, why = OD.approach_plan(tr, table_z, d, x, y)
    if plan is None:
        stop(f"Not possible with the handle at {a.angle:+.0f} deg, {a.out:.0f} cm out: {why}. Try another "
             "--out (30 to 38) or --angle.")
    if a.turn_deg is None:
        d["turn_deg"] = round(OD.square_turn(tr, plan["qS"]), 1)     # exactly square to a level bar
        print(f"The wrist will turn {d['turn_deg']:+.0f} deg to be square to the handle.")
    input(f"\nKeep the oven AWAY for now. Press Enter: the arm goes to where it will grip the handle "
          f"({a.angle:+.0f} deg, {a.out:.0f} cm out, {a.handle_cm:.1f} cm up), {plan['tilt']} deg from straight "
          "down (90 = level).")
    why = OD.go_in_front(tr, plan, d["turn_deg"])
    if not why:
        _, why = OD.go_ahead(tr, plan)
    if why:
        tr.set_roll_flip(0.0)
        stop(f"Could not get there: {why}.")
    print("\nPut the oven there: door CLOSED, front facing the robot's base, the handle between the open "
          "jaws\nwith the jaw tips just past the bar. The bar should sit close to the FIXED jaw (the one that "
          "does\nnot move) without touching it.")
    while True:
        s = input("If the jaws are at the wrong height, type how many cm to move them (e.g. 0.5 = up, -1 = "
                  "down).\nEnter alone = the height is right: ").strip()
        if not s:
            break
        try:
            v = float(s)
        except ValueError:
            continue
        if abs(v) > 4:
            print("At most 4 cm at a time.")
            continue
        q = tr.joints()[0]
        P = tr.fk(q)[:3, 3] + np.array([0, 0, v / 100])
        t0 = OD.arm_tilt(tr, q)
        way, _, _, why = OD._step_to(tr, q, P, (t0, t0 - 3, t0 + 3, t0 - 6))
        why = tr._execute(np.array(way), speed=0.01) if way is not None else why
        if why:
            print(f"  could not move there: {why}")
        else:
            d["grip_shift_cm"] = round(d["grip_shift_cm"] + v, 2)
            print(f"  jaws now {d['handle_cm'] + d['grip_shift_cm']:.1f} cm up")
    input("Hold or fix the oven so that it cannot slide. Press Enter: the arm backs off and takes the picture.")
    why = OD.back_off(tr, a.ahead_cm) or tr.set_roll_flip(0.0)
    if why:
        stop(f"Could not back off: {why}.")
    why, _ = OD.view_pose(tr, table_z, d, x, y, shifts=(0,))
    if why:
        stop(f"Could not reach the view pose: {why}. Try another --view-tilt, --view-back or --view-cm.")
    if not yes("Is the whole handle in the camera's view?"):
        stop("Nothing saved. Try another --view-tilt, --view-back or --view-cm.")
    img = cam.fresh()
    print(f"Opening the door (in front, wrist turned, {a.ahead_cm:.0f} cm ahead, close, down and back, hold "
          f"{a.hold_s:.0f} s) ...")
    r = OD.open_motion(tr, table_z, d, x, y)
    print("  ->", r.reason)
    why, _ = OD.view_pose(tr, table_z, d, x, y)
    after_img = cam.fresh()
    ok = yes("Did it open the door properly?")
    go_rest(tr, cam)
    if not ok:
        sys.exit("Nothing saved. If the pull stopped or slipped: check --hinge-cm (the hinge's height above "
                 "the table) and the height of the jaws on the bar, or try a smaller --open-deg.")
    os.makedirs(DEMOS, exist_ok=True)
    cv2.imwrite(jpg, img)
    cv2.imwrite(after, after_img)
    old = json.load(open(pj)) if os.path.exists(pj) else {}
    d.update({"action": "opendoor", "object": a.object, "box": old.get("box"),
              "taught_at": {"angle_deg": a.angle, "out_cm": a.out}})
    json.dump(d, open(pj, "w"), indent=2)
    print(f"Saved {os.path.relpath(pj, HERE)} and its pictures.")
    ask_box("opendoor", a.object)


def teach_place(a):
    import numpy as np
    tr, ARM, cam, table_z, from_cyl = connect()
    pj, jpg, _, _ = paths("place", a.object)
    size, gap, grasp_h = a.size_cm / 100, a.gap_cm / 100, tr.s["grasp_height"]
    release = size + grasp_h + gap                 # tips above the surface when stacked
    print("Opening the jaws.")
    tr.set_gripper(tr.s["gripper_open"])
    print(f"Going to the start pose (angle {a.angle:+.0f} deg, {a.out:.0f} cm out) ...")
    why = start_pose(tr, from_cyl, table_z, a.angle, a.out, a.distance / 100, release)
    if why:
        go_rest(tr, cam)
        sys.exit(f"Could not reach the start pose: {why}. Try another --angle/--out.")
    q = tr.joints()[0]
    S = tr.fk(q)[:3, 3].copy()
    k, ax = tr._axis(q)
    tilt = tr.signed_tilt()
    depth, _ = tr.depth_to(release)
    E2 = S + ax * depth                            # release point on the target
    E1 = E2 - np.array([0.0, 0.0, size])           # the same spot, one block lower: the table

    def back_to_start():
        r = tr.move_to(*S)
        tr.orient(tilt)
        return r

    def hold_block(prompt):
        input(prompt + " Press Enter: the jaws close on it.")
        tr.set_gripper(tr.s["gripper_closed"], seconds=0.8)
        time.sleep(0.5)

    while True:
        hold_block("\nStep 1: put a block between the open jaws (it becomes the target).")
        print("Setting it down on the table ...")
        print("  ->", tr.set_down(E1, "set the target down").reason)
        back_to_start()
        hold_block("\nStep 2: leave the target where it is. Put a second block between the open jaws,\n"
                   "where it should sit when it is placed.")
        held_img = cam.fresh()
        held = tr.joints()[1]
        print("Placing it on the target ...")
        print("  ->", tr.set_down(E2, "place").reason)
        back_to_start()
        if yes("Did the second block land on the target properly?"):
            break
        if not yes("Try steps 1 and 2 again (clear the blocks away first)?"):
            go_rest(tr, cam)
            sys.exit("Nothing saved. Adjust --distance, --gap-cm or the start spot and try again.")
    input("\nStep 3: take the TOP block off (leave the target). Press Enter to take the place "
          "picture from here.")
    img = cam.fresh()
    go_rest(tr, cam)
    os.makedirs(DEMOS, exist_ok=True)
    cv2.imwrite(jpg, img)
    cv2.imwrite(jpg[:-4] + "_held.jpg", held_img)
    old = json.load(open(pj)) if os.path.exists(pj) else {}
    d = {"action": "place", "object": a.object, "box": old.get("box"), "held_box": old.get("held_box"),
         "distance_cm": a.distance, "tilt_deg": round(float(tilt), 1),
         "size_cm": a.size_cm, "gap_cm": a.gap_cm,
         "release_cm": round(release * 100, 2),     # tips above the recorded surface at release
         "held_reading": round(float(held), 1)}
    d["taught_at"] = {"angle_deg": a.angle, "out_cm": a.out}   # the spot, to teach it again
    json.dump(d, open(pj, "w"), indent=2)
    print(f"Saved {os.path.relpath(pj, HERE)}: release point {d['release_cm']} cm above the surface, "
          f"start {a.distance} cm back along the gripper, tilt {d['tilt_deg']:.0f} deg.")
    ask_box("place", a.object)
    ask_box("place", a.object, held=True)


def teach_rub(a):
    """Rub, done by the robot: you put the tool (the duster) in the jaws, held as the pick will
    hold it; the robot goes to the spot (--angle, --out) --look-cm up, lowers the tool straight
    down until it touches (the contact height), rubs there (--strokes x +-(--stroke-cm)), goes
    back up; you take the tool out; the picture of the rubbed area is taken from up there."""
    import numpy as np
    from actions_largepick import close_firm
    from arm_geometry import point
    tr, ARM, cam, table_z, from_cyl = connect()
    pj, jpg, after, _ = paths("rub", a.object)
    print("Opening the jaws.")
    tr.set_gripper(tr.s["gripper_open"])
    input(f"\nPut the rubbing tool between the open jaws, held the way the pick will grip it (same side, "
          f"about as high up from its bottom). Press Enter: the jaws close on it.")
    g = close_firm(tr)
    if g <= tr.s["gripper_closed"] + tr.s["hold_threshold"]:
        input("The jaws closed on nothing. Press Enter to go to rest.")
        go_rest(tr, cam)
        sys.exit("Nothing saved.")
    x, y, _ = from_cyl(a.angle, a.out, 0, table_z)
    f = tr.floor_z(x, y)
    if f is None:
        go_rest(tr, cam)
        sys.exit(f"angle {a.angle:+.0f} deg, {a.out:.0f} cm out is not in the recorded workspace.")
    print(f"Going above the rub spot (angle {a.angle:+.0f} deg, {a.out:.0f} cm out, {a.look_cm:.0f} cm up) ...")
    r = tr.move_to(x, y, f + a.look_cm / 100)
    o = r
    if r.ok:
        for t_ in (0, 10, 20, 30, 40, 50):           # as near straight down as works here
            o = point(tr, t_)
            if o.ok:
                break
    if not r.ok or not o.ok:
        go_rest(tr, cam)
        sys.exit(f"Could not get above the rub spot: {r.reason if not r.ok else o.reason}.")
    q = tr.joints()[0]
    look = tr.fk(q)[:3, 3].copy()
    tilt = tr.signed_tilt()
    print("Lowering the tool until it touches ...")      # straight down, keeping the direction
    k, ax = tr._axis(q)
    bottom = np.array([look[0], look[1], f])
    plan, why = tr._axis_line(q, bottom, ax, k)
    if plan is None:
        go_rest(tr, cam)
        sys.exit(f"Cannot lower the tool here ({why}).")
    why = tr._execute(np.array(plan), speed=0.01, contact_tol=tr.s["contact_tol"], learn_deg=2.0,
                      settle=False, contact_below=tr._contact_zone_top(look, bottom))
    z_touch = float(tr.where()["xyz"][2])
    if why:
        contact_z = z_touch - a.rub_press_cm / 100
        print(f"  touched at {(z_touch - table_z) * 100:.1f} cm up; rubbing {a.rub_press_cm:.1f} cm lower "
              "than that")
    else:                                      # no touch felt: never press below the surface
        contact_z = z_touch
        print(f"  WARNING: no touch felt down to the recorded surface ({(z_touch - table_z) * 100:.1f} cm "
              "up); rubbing there")
    q = tr.joints()[0]
    up, _ = tr._axis_line(q, look, ax, k)
    if up is not None:
        tr._execute(np.array(up), speed=0.02)
    print(f"Rubbing ({a.strokes} x +-{a.stroke_cm:.0f} cm) ...")
    import actions_rub
    r = actions_rub.rub(tr, tuple(look), tilt, contact_z, a.stroke_cm / 100, a.strokes)
    print("  ->", r.reason)
    after_img = cam.fresh()
    input("Hold the tool: the jaws will open. Take it out, then press Enter.")
    tr.set_gripper(tr.s["gripper_open"])
    input("Clear the view (hands and the tool away from the rubbed area), then press Enter for the picture.")
    img = cam.fresh()
    ok = yes("Did it rub the area properly?")
    go_rest(tr, cam)
    if not ok:
        sys.exit("Nothing saved. Adjust --look-cm, --rub-press-cm, --stroke-cm or the tool's grip and try again.")
    os.makedirs(DEMOS, exist_ok=True)
    cv2.imwrite(jpg, img)
    cv2.imwrite(after, after_img)
    old = json.load(open(pj)) if os.path.exists(pj) else {}
    d = {"action": "rub", "object": a.object, "box": old.get("box"),
         "up_cm": round((float(look[2]) - table_z) * 100, 1), "tilt_deg": round(float(tilt), 1),
         "contact_up_cm": round((contact_z - table_z) * 100, 1),
         "stroke_cm": a.stroke_cm, "strokes": a.strokes}
    d["taught_at"] = {"angle_deg": a.angle, "out_cm": a.out}   # the spot, to teach it again
    json.dump(d, open(pj, "w"), indent=2)
    print(f"Saved {os.path.relpath(pj, HERE)}: looks from {d['up_cm']} cm up, tilted {d['tilt_deg']:.0f} deg, "
          f"rubs at {d['contact_up_cm']} cm up.")
    ask_box("rub", a.object)


def teach_held(a):
    tr, ARM, cam, table_z, _ = connect()
    pj, jpg, after, _ = paths(a.action, a.object)
    print("\nOpening the jaws fully (they stay open; only the ARM goes limp).")
    tr.set_gripper(tr.s["gripper_open"])
    print("The ARM motors will go LIMP. Hold the arm before continuing.")
    input("Press Enter when you are holding the arm...")
    tr.robot.bus.disable_torque(ARM)
    if a.action == "drop":
        input("\nHold the gripper above the container's opening, where it should let go of an\n"
              "object, at that height and tilt. Keep it still and press Enter.")
    else:
        input("\nHold the gripper above the place to rub, at the height and tilt it should LOOK\n"
              "from (the place in view, nothing in the jaws). Keep it still and press Enter.")
    q, _ = tr.joints()
    p = tr.fk(q)[:3, 3]
    tilt = tr.signed_tilt(q)
    img = cam.fresh()
    problem = tr.check_point(p)
    d = {"action": a.action, "object": a.object, "box": None,
         "up_cm": round((float(p[2]) - table_z) * 100, 1), "tilt_deg": round(float(tilt), 1)}
    if a.action == "rub":
        input("\nPut the rubbing tool (e.g. the eraser) between the open jaws and press Enter:\n"
              "the jaws close on it.")
        tr.set_gripper(tr.s["gripper_closed"], seconds=0.8)
        input("Now lower the gripper straight down, keeping the tilt, until the tool just\n"
              "touches the surface. Keep it still and press Enter.")
        q2, _ = tr.joints()
        p2 = tr.fk(q2)[:3, 3]
        d["contact_up_cm"] = round((float(p2[2]) - table_z) * 100, 1)
        d["stroke_cm"], d["strokes"] = a.stroke_cm, a.strokes
        cv2.imwrite(after, cam.fresh())
        if d["contact_up_cm"] >= d["up_cm"]:
            print("WARNING: the contact height is not below the looking height.")
        input("Hold the tool: the jaws will open. Press Enter.")
        tr.set_gripper(tr.s["gripper_open"])
    print("\nKeep holding the arm where it is: the motors take it back under power.")
    input("Press Enter, then let go once it feels stiff...")
    q, g = tr.joints()
    tr.bias[:] = 0
    tr._send(q, g)                       # hold the current pose first, so nothing jumps
    tr.robot.bus.enable_torque(ARM)
    time.sleep(0.5)
    go_rest(tr, cam)
    os.makedirs(DEMOS, exist_ok=True)
    cv2.imwrite(jpg, img)
    old = json.load(open(pj)) if os.path.exists(pj) else {}
    d["box"] = old.get("box")
    json.dump(d, open(pj, "w"), indent=2)
    ang, r = math.degrees(math.atan2(p[1], p[0])), math.hypot(p[0], p[1]) * 100
    print(f"Saved {os.path.relpath(pj, HERE)}: {d['up_cm']} cm up, tilted {d['tilt_deg']:.0f} deg "
          f"(recorded at angle {ang:+.0f} deg, {r:.1f} cm out)"
          + (f", contact at {d['contact_up_cm']} cm up" if a.action == "rub" else "") + ".")
    if problem:
        print(f"WARNING: the arm is not allowed there ({problem}): the robot will refuse this "
              "height wherever that is true. Record the workspace there, or teach another pose.")
    ask_box(a.action, a.object)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--action", required=True,
                    choices=["pick", "sidepick", "largepick", "fold", "opendoor", "push", "drop", "place", "rub"])
    ap.add_argument("--object", required=True, help="a short name: letters, digits, - and _")
    ap.add_argument("--distance", type=float, default=None,
                    help="pick/push: start this many cm back along the gripper (default 3); "
                         "sidepick: the level in-move to the object (default 5)")
    ap.add_argument("--push-cm", type=float, default=None,
                    help="push: go this far straight down from the start pose (default: --distance "
                         "+ 1, i.e. down to the surface; set it to reach just into the button)")
    ap.add_argument("--stroke-cm", type=float, default=3.0, help="rub: stroke +- this many cm (default 3)")
    ap.add_argument("--look-cm", type=float, default=15.0,
                    help="rub: the robot looks at the rubbed area from this high above the surface "
                         "(default 15)")
    ap.add_argument("--rub-press-cm", type=float, default=0.3,
                    help="rub: rub this much lower than where the tool first touched (default 0.3)")
    ap.add_argument("--size-cm", type=float, default=3.0,
                    help="place: the blocks' size in cm: the target's height and the held block's "
                         "width (default 3)")
    ap.add_argument("--height-cm", type=float, default=6.0,
                    help="sidepick: the jaw tips' height above the surface where they close (the "
                         "object's middle, default 6)")
    ap.add_argument("--lift-cm", type=float, default=4.0,
                    help="sidepick, fold: lift this far after closing (default 4)")
    ap.add_argument("--gap-cm", type=float, default=0.5,
                    help="place: let go this far above resting on the target (default 0.5)")
    ap.add_argument("--strokes", type=int, default=4, help="rub: number of back-and-forth strokes (default 4)")
    ap.add_argument("--angle", type=float, default=0.0, help="pick/push: start spot, degrees (default 0)")
    ap.add_argument("--out", type=float, default=None,
                    help="start spot, cm out (default 22; sidepick 30: a near-level gripper needs "
                         "about 23 cm + the in-move)")
    ap.add_argument("--above-cm", type=float, default=18.0,
                    help="sidepick: the picture is taken pointing down with the jaws this high above "
                         "the surface (default 18: about 5 cm over a 13 cm bottle)")
    ap.add_argument("--view-cm", type=float, default=None,
                    help="largepick, fold, opendoor: the view pose's height above the surface "
                         "(default 17; opendoor 27)")
    ap.add_argument("--view-tilt", type=float, default=None,
                    help="largepick: the view pose's tilt toward the object, deg from straight down "
                         "(default 30; opendoor 60)")
    ap.add_argument("--view-back", type=float, default=None,
                    help="largepick: the view pose's jaw tips this many cm closer to the base than "
                         "the grip point (default 4; opendoor 5)")
    ap.add_argument("--grip-cm", type=float, default=1.0,
                    help="largepick, fold: the jaw tips' height above the surface where they close "
                         "(default 1; for a towel 0)")
    ap.add_argument("--release-cm", type=float, default=1.0,
                    help="fold: let the corner go this high above the surface (default 1)")
    ap.add_argument("--arc-max-cm", type=float, default=10.0,
                    help="fold: carry the corner at most this high (default 10; else half the way over)")
    ap.add_argument("--handle-cm", type=float, default=14.5,
                    help="opendoor: the handle bar's height above the table, door closed (default 14.5)")
    ap.add_argument("--hinge-cm", type=float, default=2.5,
                    help="opendoor: the height of the hinge the door turns about (default 2.5)")
    ap.add_argument("--ahead-cm", type=float, default=8.0,
                    help="opendoor: how far in front of the handle the wrist is turned (default 8)")
    ap.add_argument("--open-deg", type=float, default=80.0,
                    help="opendoor: pull the door this far open (default 80; 90 = level)")
    ap.add_argument("--hold-s", type=float, default=20.0,
                    help="opendoor: hold the open door this many seconds (default 20)")
    ap.add_argument("--turn-deg", type=float, default=None,
                    help="opendoor: turn the wrist this much to grip (default: worked out, about 90, "
                         "the way shake turns on this robot: DIRECTION in actions_shake.py)")
    ap.add_argument("--box-only", action="store_true", help="only redraw the box on the saved picture")
    a = ap.parse_args()
    if a.distance is None:
        a.distance = 5.0 if a.action == "sidepick" else 3.0
    door = a.action == "opendoor"
    a.view_cm = a.view_cm if a.view_cm is not None else (27.0 if door else 17.0)
    a.view_tilt = a.view_tilt if a.view_tilt is not None else (60.0 if door else 30.0)
    a.view_back = a.view_back if a.view_back is not None else (5.0 if door else 4.0)
    if a.push_cm is None:
        a.push_cm = a.distance + 1.0
    if a.out is None:
        a.out = 34.0 if door else 30.0 if a.action in ("sidepick", "largepick") else 22.0
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.object):
        sys.exit("--object: use letters, digits, - and _ only (e.g. cube, red_block).")
    if a.box_only:
        ask_box(a.action, a.object)
        if a.action == "place":
            ask_box(a.action, a.object, held=True)
    elif a.action in ("pick", "push"):
        teach_on_sight(a)
    elif a.action == "place":
        teach_place(a)
    elif a.action == "sidepick":
        teach_sidepick(a)
    elif a.action == "largepick":
        teach_largepick(a)
    elif a.action == "opendoor":
        teach_opendoor(a)
    elif a.action == "fold":
        teach_fold(a)
    elif a.action == "rub":
        teach_rub(a)
    else:
        teach_held(a)

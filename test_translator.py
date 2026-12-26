#!/usr/bin/env python3
"""Step-by-step tests for the translator. Run them in this order; each must pass first.

  python3 test_translator.py dryrun            A. no motion: where can the gripper point down?
  python3 test_translator.py refuse            B. no motion: unsafe targets must be refused
  python3 test_translator.py hover             C. slow moves to up to 9 points (18-32 cm out), 10 cm above the table
  python3 test_translator.py repeat X Y        D. reach one point (cm) from 5 directions
  python3 test_translator.py collide           E. back and forth; block it with a soft object
  python3 test_translator.py pick              F. the robot shows where to put the cube, then picks it
  python3 test_translator.py place             G. the same, then puts the cube down at another spot
  (pick X Y / place X Y DX DY use your own spots, in cm)

Keep a hand near the servo power plug for every test that moves (C to G).
"""
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from translator import Translator, ARM

cmd = sys.argv[1] if len(sys.argv) > 1 else ""
args = [float(a) / 100 for a in sys.argv[2:]]          # cm on the command line -> m


def grid_points(tr, height):
    """Up to 3 x 3 points in the reliable zone (18-32 cm out), each a height above the
    recorded floor there, skipping anything not allowed."""
    pts = []
    for r in (0.18, 0.25, 0.32):
        for a in np.radians((-40, 0, 40)):
            x, y = r * math.cos(a), r * math.sin(a)
            f = tr.floor_z(x, y)
            if f is not None and not tr.check_point((x, y, f + height)):
                pts.append((x, y, f + height))
    return pts


def choose_spot(tr, avoid=None):
    """A good spot for a cube: 20-28 cm out, near straight ahead, where the recorded floor
    is lowest (the jaw tips touched the table there). Avoids a spot given in avoid."""
    best = None
    for r in (0.24, 0.22, 0.26, 0.20, 0.28):
        for a in (0, -10, 10, -20, 20, -30, 30):
            x, y = r * math.cos(math.radians(a)), r * math.sin(math.radians(a))
            if avoid is not None and math.hypot(x - avoid[0], y - avoid[1]) < 0.08:
                continue
            f = tr.floor_z(x, y)
            if f is None or tr.check_point((x, y, f + 0.05)) or tr.check_point((x, y, f + tr.s["grasp_height"]), pick=True):
                continue
            if best is None or f < best[2] - 0.005:
                best = (x, y, f)
    return best


def show_spot(tr, x, y):
    """Hover the open gripper above (x, y) so the person can put the cube under it."""
    f = tr.floor_z(x, y)
    print(f"Spot: x = {x*100:.1f} cm, y = {y*100:.1f} cm. Moving the open gripper above it...")
    r = tr.move_to(x, y, f + 0.08)   # 8 cm: room to get moving before the contact zone
    print(f"  {r}")
    if not r.ok:
        return False
    tr.set_gripper(tr.s["gripper_open"])
    input("  Put the cube on the table right under the open jaws, centred between them.\n"
          "  Keep your hand clear, then press Enter...")
    return True


def moving(tr):
    tr.connect()
    print("Connected. Moving to the ready pose (the straight-down pose you taught).")
    print(tr.ready())


if cmd == "dryrun":
    tr = Translator(offline=True)
    pts = [json.loads(l)["xyz"] for l in open(os.path.join(HERE, "workspace", "points.jsonl")) if '"xyz"' in l]
    pts = np.array(pts)[::5]
    reasons, rows, misses = {}, [], []                   # rows: reach, reachable, tilt
    for p in pts:
        x, y, _ = p
        f = tr.floor_z(x, y)
        if f is None:
            continue
        z = f + 0.08                                    # test each spot 8 cm above its floor
        if tr.check_point([x, y, z]):
            continue
        q, why = tr.ik(tr.rest_q, np.array([x, y, z]))
        rows.append((math.hypot(x, y), q is not None, tr.last_tilt if q is not None else np.nan))
        if q is None:
            if "misses by" in why:
                misses.append(float(why.split("misses by ")[1].split(" mm")[0]))
            key = why.split(" (")[0]
            reasons[key] = reasons.get(key, 0) + 1
    rows = np.array(rows, float)
    n, ok = len(rows), int(rows[:, 1].sum())
    straight = int(((rows[:, 1] == 1) & (rows[:, 2] <= tr.s["tilt_tol_deg"])).sum())
    print(f"Spots tested (8 cm above the recorded floor, inside the safe area): {n}")
    print(f"Reachable: {ok} ({100*ok/max(n,1):.0f}%), of which straight down: {straight}, tilted: {ok - straight}")
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  not reachable: {k}: {v}")
    if misses:
        print(f"  (misses: median {np.median(misses):.0f} mm, largest {max(misses):.0f} mm)")
    print("  reach band      reachable   median tilt   largest tilt")
    for lo in (0.09, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        m = (rows[:, 0] >= lo) & (rows[:, 0] < lo + 0.05)
        if m.any():
            t = rows[m & (rows[:, 1] == 1), 2]
            tilt = f"{np.median(t):5.0f} deg     {t.max():5.0f} deg" if len(t) else "    -             -"
            print(f"  {lo*100:2.0f}-{(lo+0.05)*100:2.0f} cm       {100*rows[m,1].mean():4.0f}%      {tilt}   ({m.sum()} spots)")

elif cmd == "refuse":
    tr = Translator(offline=True)
    x, y = 0.25, 0.0
    f = tr.floor_z(x, y)
    if f is None:
        sys.exit("The spot 25 cm straight ahead was never recorded; record the workspace first.")
    tests = [("below the lowest recorded height", (x, y, f - 0.01), False),
             ("just above it, but not a pick", (x, y, f + 0.01), False),
             ("too close to the base", (0.04, 0.0, 0.10), False),
             ("too far out", (0.60, 0.0, 0.05), False),
             ("behind the robot (never recorded)", (-0.20, 0.0, 0.10), False),
             ("too high", (x, y, tr.model["z_max_m"] + 0.05), False)]
    passed = 0
    for name, p, pick in tests:
        why = tr.check_point(p, pick)
        print(f"  {'PASS' if why else 'FAIL'}  {name}: {why or 'was NOT refused'}")
        passed += bool(why)
    print(f"  {'PASS' if not tr.check_point((x, y, f + 0.08)) else 'FAIL'}  a normal point 8 cm above the floor is allowed")
    print(f"  {'PASS' if not tr.check_point((x, y, f + 0.005), pick=True) else 'FAIL'}  a pick may go down near the floor")
    print(f"  move_by of 8 cm -> {tr.move_by(0.08, 0, 0)}")
    print(f"\n{passed} of {len(tests)} unsafe targets refused")

elif cmd == "hover":
    tr = Translator()
    moving(tr)
    try:
        for p in grid_points(tr, 0.10):
            input(f"Next: {np.round(np.array(p)*100,1)} cm. Enter to move (Ctrl+C to stop)...")
            r = tr.move_to(*p)
            if r.ok:
                err = np.linalg.norm(np.array(r.position) - np.array(p)) * 1000
                print(f"  {r}   distance from target {err:.0f} mm")
            else:
                print(f"  {r}")
    finally:
        print(tr.home()); tr.disconnect()

elif cmd == "repeat":
    tr = Translator()
    moving(tr)
    x, y = args[:2]
    z = tr.floor_z(x, y) + tr.s["clearance"] + 0.02
    try:
        for dx, dy in [(0.05, 0), (-0.05, 0), (0, 0.05), (0, -0.05), (0.035, 0.035)]:
            print(tr.move_to(x + dx, y + dy, z + 0.03))
            r = tr.move_to(x, y, z)
            print(f"  arrived: {r}")
            input("  Mark or photograph where the jaw tips are, then press Enter...")
    finally:
        print(tr.home()); tr.disconnect()

elif cmd == "collide":
    tr = Translator()
    moving(tr)
    a = c = None
    for r in (0.25, 0.22, 0.28, 0.20):        # two points the same distance out, left and right
        pa = (r * math.cos(math.radians(-25)), r * math.sin(math.radians(-25)))
        pc = (r * math.cos(math.radians(25)), r * math.sin(math.radians(25)))
        fa, fc = tr.floor_z(*pa), tr.floor_z(*pc)
        if fa is None or fc is None:
            continue
        z = max(fa, fc) + 0.06
        if not tr.check_point((*pa, z)) and not tr.check_point((*pc, z)):
            a, c = (*pa, z), (*pc, z)
            break
    if a is None:
        sys.exit("No pair of safe points for this test; record more of the workspace in front of the robot.")
    print(f"Moving between {np.round(np.array(a)*100,1)} and {np.round(np.array(c)*100,1)} cm.")
    try:
        print("Moving back and forth. Put a soft object (a sponge, your open hand) in the path.")
        for i in range(6):
            r = tr.move_to(*(a if i % 2 == 0 else c))
            print(f"  {r}")
            if not r.ok and "collision" in r.reason:
                print("PASS: it stopped on contact."); break
    finally:
        input("Remove the object, then press Enter to go home...")
        print(tr.home()); tr.disconnect()

elif cmd in ("pick", "place"):
    tr = Translator()
    moving(tr)
    try:
        if len(args) >= 2:
            x, y = args[:2]
        else:
            spot = choose_spot(tr)
            if spot is None:
                sys.exit("No good pick spot found; record more of the area in front, touching the table.")
            x, y, _ = spot
        if show_spot(tr, x, y):
            r = tr.pick()                  # straight down from the hover point
            print(f"pick: {r}")
            if cmd == "pick" and tr.joints()[1] > tr.s["gripper_closed"] + tr.s["hold_threshold"]:
                input("Press Enter to put the cube back down...")
                print(f"put down: {tr.put_down()}")
            holding = tr.joints()[1] > tr.s["gripper_closed"] + tr.s["hold_threshold"]
            if cmd == "place" and holding:   # go on if the cube is held, even if the lift fell short
                if len(args) >= 4:
                    dx, dy = args[2:4]
                else:
                    d = choose_spot(tr, avoid=(x, y))
                    dx, dy = (d[0], d[1]) if d else (None, None)
                if dx is None:
                    print("No second spot found to release the cube.")
                else:
                    print(f"place at x = {dx*100:.1f}, y = {dy*100:.1f} cm: {tr.place(dx, dy)}")
    finally:
        print(tr.home()); tr.disconnect()

else:
    print(__doc__)

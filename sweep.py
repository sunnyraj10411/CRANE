#!/usr/bin/env python3
"""Sweep the wrist camera over the recorded (safe) area in one continuous motion and
record it as a video, with the servo positions for every frame.

The arm sweeps around the base in arcs (rings), alternating direction, from the inner
ring to the outer one, at a level height above the table (and at least 5 cm above
anything recorded high, such as the bin). It does not stop to
take pictures. Only places inside the recorded area are visited.

  surveys/sweep_000/
    video.mp4      the wrist camera, 10 frames a second
    states.jsonl   one line per video frame: time, ring, gripper-tip xyz (m), servo
                   positions (degrees), gripper
    sweep.json     settings, the planned rings, and anything that was skipped

The gripper is left as it is (open, closed, or holding something).

Run (from ~/so101, next to translator.py and record_demos.py):
  python3 sweep.py                  # rings 8 cm apart, 20 cm above the table, 4 cm/s
  python3 sweep.py --ring 6         # rings closer together (more overlap)
  python3 sweep.py --height 15      # lower: more detail, sees less of the table
  python3 sweep.py --speed 3        # slower: less motion blur
  python3 sweep.py --last-pitch 60  # last ring: gripper tipped up 60 deg (default 90 = level)
  python3 sweep.py --last-up 5      # last ring 5 cm higher than the others (default 0)
  python3 sweep.py --replan         # plan again (the plan is saved and reused otherwise)
  python3 sweep.py --plan           # print the rings only, no motion (without the
                                    # servo limits, which are only known once connected)

Keep a hand near the servo power plug. Ctrl+C stops; the robot then goes home.
"""
import argparse, json, math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from translator import Translator
from record_demos import Camera, Recorder, CAMERA


# Close to the base, and far to the side or behind it, the arm cannot keep the camera
# pointing down at survey height (moves there are refused), so the sweep stays outside
# MIN_RING and within MAX_ANGLE degrees of straight ahead.
MIN_RING = 0.16
MAX_ANGLE = 75


def rings(tr, ring_gap, height, step_deg=5, last_up=0.0):
    """Arcs around the base covering the recorded area: for each radius, the points every
    step_deg degrees that are recorded and allowed at height above the floor there.
    Returns a list of rings, each a list of (x, y, z) by angle, inner first."""
    c = tr.model["cell_m"]
    keys = [tuple(map(int, k.split(","))) for k in tr.model["cells"]]
    radii = [math.hypot((i + 0.5) * c, (j + 0.5) * c) for i, j in keys]
    r_min = max(min(radii), MIN_RING)
    r_max = min(max(radii), tr.s["max_reach"] - 0.01)
    # ride at a level height above the table (not above each spot's recorded floor), but
    # always at least 5 cm above anything recorded high, such as the bin
    floors = sorted(v[0] for v in tr.model["cells"].values())
    table = floors[len(floors) // 10]             # the table: low, but not the very lowest point
    out = []
    radii_list = list(np.arange(r_min, r_max + 1e-9, ring_gap))
    if r_max - radii_list[-1] > ring_gap / 2:       # one more ring at the outer edge
        radii_list.append(r_max)
    for r in radii_list:
        extra = last_up if r == radii_list[-1] else 0.0     # the outer (last) ring higher
        pts = []
        for a in np.radians(np.arange(-MAX_ANGLE, MAX_ANGLE + 1e-9, step_deg)):
            x, y = r * math.cos(a), r * math.sin(a)
            f = tr.floor_z(x, y)
            if f is None:
                continue
            z = max(table + height + extra, f + 0.05)
            if tr.check_point((x, y, z)):
                continue
            # keep only points the arm can actually reach (inside its joint limits)
            q, why = tr.ik(tr.ready_q, (x, y, z))
            if q is not None:
                pts.append((x, y, z, a))
        if not pts:
            continue
        pts.sort(key=lambda p: p[3])
        out.append([(x, y, z) for x, y, z, _ in pts])
    return out


def serpentine(ring_list, outward=True, flip=False):
    """Rings in order (inner first if outward), every other ring reversed so the arm
    sweeps back and forth; flip reverses the direction of the first ring."""
    rl = ring_list if outward else ring_list[::-1]
    return [r[::-1] if (k % 2 == 1) != flip else list(r) for k, r in enumerate(rl)]


def joint_link(tr, q_from, p, max_step_deg=1.0):
    """Joint waypoints from q_from to a posture that reaches p, moving all joints together
    (used where the Cartesian path would need a sudden swing). Every waypoint's gripper
    position is checked against the safe area. Returns (waypoints, reason)."""
    q_to, why = tr.ik(q_from, p)
    if q_to is None:
        return None, why
    return joint_move(tr, q_from, q_to, max_step_deg)


def pitched_R(tr, x, y, pitch_deg):
    """The straight-down gripper orientation at (x, y), tipped up by pitch_deg about the
    horizontal axis across the arm, so the gripper points outward (90 = level with the
    table, pointing away from the base)."""
    R = tr.target_R(x, y)
    k = int(np.argmin(R[2, :]))                    # the gripper's pointing axis (down now)
    a = math.atan2(y, x)
    axis = np.array([-math.sin(a), math.cos(a), 0.0])
    out = np.array([math.cos(a), math.sin(a), 0.0])
    for sign in (1, -1):
        th = math.radians(pitch_deg) * sign
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        Rot = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
        Rp = Rot @ R
        if Rp[:, k] @ out > 0:                     # pointing outward, not back at the base
            return Rp
    return R


def pitched_ik(tr, q_seed, p, pitch_deg, tol_deg=15):
    """Joints that put the jaw tips at p with the gripper tipped up by pitch_deg. If that
    is not possible, less tip (in 15 degree steps, down to 30). Returns (q, pitch) or
    (None, reason). (Thorough and slow; the result is saved, see PLAN_FILE.)"""
    for pitch in range(int(pitch_deg), 29, -15):
        R_t = pitched_R(tr, p[0], p[1], pitch)
        for seed in (q_seed, tr.nearest_seed(p)):
            if seed is None:
                continue
            for w in (0.2, 0.05):
                q, err, ang = tr._solve(seed, np.asarray(p, float), R_t, w)
                if err <= tr.s["ik_tol"] and ang <= tol_deg:
                    return q, pitch
    return None, f"cannot tip the gripper up here (even {30} degrees)"


def joint_move(tr, q_from, q_to, max_step_deg=1.0):
    """Joint waypoints from q_from to q_to, all joints together, each gripper position
    checked against the safe area. Returns (waypoints, reason)."""
    n = max(1, int(np.ceil(np.max(np.abs(q_to - q_from)) / max_step_deg)))
    seg = [q_from + (q_to - q_from) * k / n for k in range(1, n + 1)]
    for q in seg:
        bad = tr.check_point(tr.fk(q)[:3, 3])
        if bad:
            return None, f"joint move: {bad}"
    return seg, ""


def plan_sweep(tr, ring_list, q_start, last_pitch=0):
    """Joint waypoints through every ring point in order. Each point is reached along the
    arc from the previous one; where that would need a sudden swing (or too much tilt on
    the way), the arm changes posture with a short, checked joint move instead. A point
    that cannot be reached either way is skipped. Returns (plan, labels, skipped)."""
    plan, labels, skipped, q = [], [], [], q_start
    pitches = []
    for k, ring in enumerate(ring_list, 1):
        last = k == len(ring_list) and last_pitch > 0
        for p in ring:
            if last:
                # the last ring: gripper tipped up toward level, so the camera (which is
                # not parallel to the gripper) looks out across the table
                q_to, pitch = pitched_ik(tr, q, p, last_pitch)
                if q_to is None:
                    skipped.append({"ring": k, "xyz_m": [round(v, 4) for v in p], "reason": pitch})
                    continue
                seg, why = joint_move(tr, q, q_to)
                if seg is None:
                    skipped.append({"ring": k, "xyz_m": [round(v, 4) for v in p], "reason": why})
                    continue
                pitches.append(pitch)
                plan += list(seg)
                labels += [f"ring {k}"] * len(seg)
                q = seg[-1]
                continue
            seg, why = tr.plan_line(p, start_q=q)
            if seg is None:
                seg, why2 = joint_link(tr, q, p)
                if seg is None:
                    skipped.append({"ring": k, "xyz_m": [round(v, 4) for v in p], "reason": f"{why}; {why2}"})
                    continue
            plan += list(seg)
            labels += [f"ring {k}"] * len(seg)
            q = seg[-1]
        print(f"  ring {k} planned", flush=True)
    if pitches:
        print(f"Last ring: gripper tipped up {min(pitches)} to {max(pitches)} degrees from pointing down.")
    return plan, labels, skipped


PLAN_FILE = "sweep_plan.json"     # the last planned sweep, reused while nothing changed


def plan_key(tr, a):
    """What the plan depends on: the settings, the workspace model file and the servo
    limits. If any of these changes, the sweep is planned again."""
    m = tr.s["model"]
    st = os.stat(m)
    return {"ring": a.ring, "height": a.height, "last_pitch": a.last_pitch, "last_up": a.last_up,
            "model": [os.path.abspath(m), st.st_size, int(st.st_mtime)],
            "ranges": {j: [round(v, 1) for v in r] for j, r in sorted(tr.ranges.items())}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ring", type=float, default=8, help="cm between rings (default 8)")
    ap.add_argument("--height", type=float, default=20, help="cm above the table (default 20)")
    ap.add_argument("--speed", type=float, default=4, help="cm per second (default 4)")
    ap.add_argument("--last-up", type=float, default=0,
                    help="cm higher for the last (outer) ring than the others (default 0)")
    ap.add_argument("--last-pitch", type=float, default=90,
                    help="tip the gripper up this many degrees on the last ring (90 = level; 0 = down)")
    ap.add_argument("--plan", action="store_true", help="only print the planned rings")
    ap.add_argument("--replan", action="store_true", help="plan the sweep again even if a saved plan fits")
    ap.add_argument("--camera", default=CAMERA)
    ap.add_argument("--out", default=os.path.join(HERE, "surveys"))
    a = ap.parse_args()

    tr = Translator(offline=a.plan)
    if a.plan:
        for k, ring in enumerate(rings(tr, a.ring / 100, a.height / 100, last_up=a.last_up / 100), 1):
            angs = [math.degrees(math.atan2(y, x)) for x, y, _ in ring]
            print(f"ring {k}: {math.hypot(*ring[0][:2])*100:.0f} cm out, {len(ring)} points, "
                  f"{min(angs):.0f} to {max(angs):.0f} deg")
        return

    cam = Camera(a.camera)
    tr.connect()
    rec = Recorder(tr, cam)
    plan_file = os.path.join(a.out, PLAN_FILE)
    key = plan_key(tr, a)
    saved = None
    if not a.replan and os.path.exists(plan_file):
        saved = json.load(open(plan_file))
        if saved.get("key") != key:
            print("The saved sweep plan is for other settings or an older workspace; planning again.")
            saved = None
    print("Connected. Moving to the ready pose.")
    r = tr.ready()
    print(" ", r)
    if not r.ok:
        print("Cannot start the sweep: the arm did not get to the ready pose (see above). Check the arm "
              "(power supply, the joint named), then run this again.")
        tr.home()
        tr.disconnect()
        cam.close()
        sys.exit(1)
    folder = None
    try:
        plan = None
        if saved:
            # same settings, same workspace, same servo limits: replay the saved sweep
            print(f"Using the saved sweep plan ({plan_file}); --replan to plan it again.")
            res = tr.move_to(*saved["start_xyz"])
            print("  to the start of the sweep:", res)
            q0, _ = tr.joints()
            if res.ok and np.max(np.abs(q0[:4] - np.array(saved["start_q"])[:4])) < 5:
                plan = np.array(saved["plan"])
                labels, skipped = saved["labels"], saved["skipped"]
                ring_list = saved["rings"]
                t_plan = None
            else:
                print("  the arm is not in the saved starting posture; planning again.")
        if plan is None:
            ring_list = rings(tr, a.ring / 100, a.height / 100, last_up=a.last_up / 100)   # with the servo limits
            if not ring_list:
                fl = sorted(v[0] for v in tr.model["cells"].values())
                table = fl[len(fl) // 10]
                ceil = (tr.model["z_max_m"] - table) * 100
                print(f"No ring of the sweep fits the recorded workspace at {a.height:.0f} cm above the table. "
                      f"The highest point you recorded is {ceil:.0f} cm above the table"
                      + (f": use  --height {max(5, int(ceil) - 2)}  or record the workspace again, lifting the "
                         "arm higher in a few places." if ceil < a.height + 1 else
                         ": check workspace_check.png (is enough area recorded?)."))
                raise SystemExit(1)
            for k, ring in enumerate(ring_list, 1):
                angs = [math.degrees(math.atan2(y, x)) for x, y, _ in ring]
                print(f"ring {k}: {math.hypot(*ring[0][:2])*100:.0f} cm out, {len(ring)} points, "
                      f"{min(angs):.0f} to {max(angs):.0f} deg")
            # the sweep can start at either end of the inner ring, or at either end of the
            # outer ring (then going inwards); use the first start the arm can get to
            for outward, flip in ((True, False), (True, True), (False, False), (False, True)):
                o = serpentine(ring_list, outward, flip)
                x, y, _ = o[0][0]
                print(f"Moving to the start of the sweep ({x*100:.0f}, {y*100:.0f}) cm ...", flush=True)
                res = tr.move_to(*o[0][0])
                print("  ", res)
                if res.ok:
                    ring_list = o
                    break
            else:
                print("Cannot get to any start of the sweep; nothing recorded.")
                return
            q0, _ = tr.joints()
            print("Planning the sweep (this can take a few minutes; it is saved for next time) ...", flush=True)
            t_plan = time.time()
            plan, labels, skipped = plan_sweep(tr, ring_list, q0, a.last_pitch)
            os.makedirs(a.out, exist_ok=True)
            json.dump({"key": key, "start_xyz": [float(v) for v in ring_list[0][0]],
                       "start_q": [float(v) for v in q0],
                       "plan": [[round(float(v), 3) for v in q] for q in plan],
                       "labels": labels, "skipped": skipped,
                       "rings": [[[float(v) for v in p] for p in ring] for ring in ring_list]},
                      open(plan_file, "w"))
            print(f"Plan saved to {plan_file}")
        speed = a.speed / 100
        secs = len(plan) * tr.s["step"] / speed
        how = "saved plan" if saved and plan is not None and t_plan is None else f"planned in {time.time() - t_plan:.0f} s"
        print(f"Sweep: {len(plan)} steps, about {secs:.0f} s; {len(skipped)} points skipped ({how}).")
        if skipped:
            from collections import Counter
            for why, n in Counter(sk["reason"] for sk in skipped).most_common(3):
                print(f"   {n} x {why}")

        os.makedirs(a.out, exist_ok=True)
        n = 0
        while os.path.exists(os.path.join(a.out, f"sweep_{n:03d}")):
            n += 1
        folder = os.path.join(a.out, f"sweep_{n:03d}")
        os.makedirs(folder)
        rec.start(folder)
        # one continuous motion; the phase in states.jsonl says which ring each frame is on
        why = ""
        for k in range(1, len(ring_list) + 1):
            part = [q for q, l in zip(plan, labels) if l == f"ring {k}"]
            if not part:
                continue
            rec.phase = f"ring {k}"
            why = tr._execute(np.array(part), speed=speed, settle=False)
            if why:
                print(f"  stopped in ring {k}: {why}")
                break
        rec.phase = "end"
        rec.stop()
        json.dump({"ring_gap_m": a.ring / 100, "height_above_table_m": a.height / 100,
                   "speed_m_s": speed, "last_ring_pitch_deg": a.last_pitch, "fps": 10, "camera": "wrist",
                   "frame": "robot base: x forward, y left, z up", "units": "degrees, metres",
                   "rings": [[[round(v, 4) for v in p] for p in ring] for ring in ring_list],
                   "skipped": skipped, "stopped": why, "frames": rec.n},
                  open(os.path.join(folder, "sweep.json"), "w"), indent=1)
        print(f"Saved {rec.n} frames to {folder}")
    except KeyboardInterrupt:
        print("\nStopped.")
        if folder and rec.thread and rec.running:
            rec.stop()
    finally:
        pull_in(tr)
        print(" ", tr.home())
        tr.disconnect()
        cam.close()


def pull_in(tr, r_to=0.24):
    """The sweep ends stretched far out (the last ring); the joint move to rest from there must
    lift the whole stretched arm, which can lag behind and be stopped. First pull the jaw tips
    in to r_to from the base at the same height (a checked move); if that is refused (e.g. a
    square recorded high on the way), straight up 6 cm and in from there. Then rest."""
    try:
        x, y, z = tr.where()["xyz"]
    except Exception:
        return
    r = math.hypot(x, y)
    if r <= r_to + 0.01:
        return
    print(f"Pulling the arm in to {r_to*100:.0f} cm out before going to rest ...")
    m = tr.move_to(x * r_to / r, y * r_to / r, z)
    print("  ", m)
    if m.ok:
        return
    print("Going straight up 6 cm first, then pulling in from there ...")
    u = tr.move_to(x, y, z + 0.06)
    print("  ", u)
    if u.ok:
        print("  ", tr.move_to(x * r_to / r, y * r_to / r, z + 0.06))


if __name__ == "__main__":
    main()

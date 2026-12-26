#!/usr/bin/env python3
"""Record pick-and-place demonstrations for later use as examples for an LLM/VLM.

You put the cube on the start spot once. Every trip starts there: the robot picks the cube
up from the start spot and puts it down at a random allowed spot on the table (a different
one each trip). Then it brings the cube back to the start spot (not recorded unless you
add --record-return). Each recorded trip (one pick + one place) is one episode:

  demos/ep_000/
    video.mp4         the wrist camera for the whole episode (10 frames a second)
    steps.json        the commands that were run, in order, with their results
    states.jsonl      one line per video frame: time, phase, gripper xyz (m), joints, gripper
    key_*.jpg         wrist views at the moments that matter:
                        key_1_before_pick.jpg    open jaws 8 cm above the cube (what the VLM sees before deciding to pick)
                        key_2_after_pick.jpg     holding the cube, lifted
                        key_3_before_release.jpg holding the cube above the place spot
                        key_4_after_release.jpg  after letting go and lifting away
    episode.json      pick and place spots, picked (cube lifted), success (cube put down at the spot), times

Run (from ~/so101, next to translator.py):
  python3 record_demos.py                   # 8 trips, start spot chosen for you
  python3 record_demos.py --trips 20        # more trips
  python3 record_demos.py --start 24.4 -8.9 # your own start spot (cm)
  python3 record_demos.py --record-return   # also save the trips back to the start spot
  python3 record_demos.py --seed 7          # the same random spots as an earlier run

Spots are on a 2.5 cm grid, 18-30 cm from the base and within 45 degrees of straight ahead, inside the recorded safe area, never
on anything recorded high (such as a bin), and at least 8 cm from the start spot.

Keep a hand near the servo power plug. Ctrl+C stops; the robot then goes home.
"""
import argparse, json, math, os, sys, threading, time
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from translator import Translator, Result, ARM

CAMERA = "/dev/v4l/by-id/YOUR-WRIST-CAMERA"
HOVER = 0.08          # open jaws this far above the floor before a pick (as in the tests)
FPS = 10
# One jaw is fixed and one moves. When the robot puts the cube down, the fixed jaw is
# right against it, so picking it up again at the same spot brings the fixed jaw down onto
# the cube. Picks of a cube the robot left are therefore shifted sideways, around the base,
# by this much: positive = counterclockwise seen from above. If the fixed jaw is on the
# other side on your robot (the jaw still bumps the cube), make it negative.
PICK_SIDE_CM = 1.0


# ------------------------------------------------------------------ camera
class Camera:
    """Keeps the newest frame from the wrist camera in a background thread."""

    def __init__(self, path, width=640, height=480):
        real = os.path.realpath(path)
        src = int(real.replace("/dev/video", "")) if real.startswith("/dev/video") else path
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            sys.exit(f"Cannot open the wrist camera {path}. Check it with: ls /dev/v4l/by-id/")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.frame, self.count, self.running = None, 0, True
        threading.Thread(target=self._loop, daemon=True).start()
        t0 = time.time()
        while self.frame is None:
            if time.time() - t0 > 8:
                sys.exit(f"No pictures from the wrist camera {path}")
            time.sleep(0.05)

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                self.frame, self.count = f, self.count + 1

    def fresh(self, n=4):
        """A frame taken after this call (waits a few frames so motion blur has passed)."""
        start, t0 = self.count, time.time()
        while self.count < start + n and time.time() - t0 < 2:
            time.sleep(0.01)
        return self.frame.copy()

    def close(self):
        self.running = False
        time.sleep(0.1)
        self.cap.release()


# ------------------------------------------------------------------ recorder
class Recorder:
    """Writes the wrist video and the robot state of one episode.

    The robot's state is not read again here (that would compete with the translator
    for the servo bus); the recorder uses the last state the translator itself read."""

    def __init__(self, tr, cam):
        self.tr, self.cam = tr, cam
        self.state = None                      # (q, g) from the translator's last read
        self.phase = "idle"
        self.thread = None
        real_joints = tr.joints

        def joints():                          # pass-through that remembers the state
            q, g = real_joints()
            self.state = (q.copy(), float(g))
            return q, g
        tr.joints = joints

    def start(self, folder):
        self.folder, self.t0, self.n = folder, time.time(), 0
        h, w = self.cam.frame.shape[:2]
        self.video = cv2.VideoWriter(os.path.join(folder, "video.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
        self.log = open(os.path.join(folder, "states.jsonl"), "w")
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        next_t = time.time()
        while self.running:
            frame = self.cam.frame.copy()
            self.video.write(frame)
            row = {"frame": self.n, "t": round(time.time() - self.t0, 3), "phase": self.phase}
            if self.state is not None:
                q, g = self.state
                row["xyz_m"] = [round(float(v), 4) for v in self.tr.fk(q)[:3, 3]]
                row["joints_deg"] = {j: round(float(v), 2) for j, v in zip(ARM, q)}
                row["gripper"] = round(g, 1)
            self.log.write(json.dumps(row) + "\n")
            self.n += 1
            next_t += 1 / FPS
            time.sleep(max(0.0, next_t - time.time()))

    def key(self, name):
        cv2.imwrite(os.path.join(self.folder, f"key_{name}.jpg"), self.cam.fresh())

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join()
        self.video.release()
        self.log.close()


# ------------------------------------------------------------------ choosing spots
def choose_pick_spot(tr):
    """20-28 cm out, near straight ahead, where the recorded floor is lowest."""
    best = None
    for r in (0.24, 0.22, 0.26, 0.20, 0.28):
        for a in (0, -10, 10, -20, 20, -30, 30):
            x, y = r * math.cos(math.radians(a)), r * math.sin(math.radians(a))
            f = tr.floor_z(x, y)
            if f is None or not spot_ok(tr, x, y):
                continue
            if best is None or f < best[2] - 0.005:
                best = (x, y, f)
    return best


def spot_ok(tr, x, y):
    """The cube can be picked and put down here: hover and grasp heights both allowed."""
    f = tr.floor_z(x, y)
    return (f is not None and not tr.check_point((x, y, f + HOVER))
            and not tr.check_point((x, y, f + tr.s["grasp_height"]), pick=True))


def choose_place_spots(tr, pick, n):
    """n spots spread over the safe area, at least 8 cm from the pick spot and from each
    other, on the table (floor no more than 3 cm above the pick spot's floor, so not on
    top of anything recorded high, such as a bin)."""
    px, py, pf = pick
    cands = []
    for r in (0.18, 0.21, 0.24, 0.27, 0.30):
        for a in range(-45, 46, 5):
            x, y = r * math.cos(math.radians(a)), r * math.sin(math.radians(a))
            f = tr.floor_z(x, y)
            if f is None or f > pf + 0.03 or math.hypot(x - px, y - py) < 0.08 or not spot_ok(tr, x, y):
                continue
            cands.append((x, y))
    chosen = []
    while cands and len(chosen) < n:      # each next spot as far as possible from those so far
        far = max(cands, key=lambda c: min(math.hypot(c[0] - o[0], c[1] - o[1])
                                           for o in chosen + [(px, py)]))
        if chosen and min(math.hypot(far[0] - o[0], far[1] - o[1]) for o in chosen) < 0.08:
            break
        chosen.append(far)
        cands.remove(far)
    return chosen


def table_spots(tr, ref_floor):
    """Every allowed cube spot on the table (2.5 cm grid, 18-30 cm out, within 45 degrees of
    straight ahead, where the arm has been tested), not on anything
    recorded high: its floor is at most 3 cm above the starting spot's floor."""
    spots = []
    for x in np.arange(0.0, 0.31, 0.025):
        for y in np.arange(-0.30, 0.31, 0.025):
            if not 0.18 <= math.hypot(x, y) <= 0.30 or abs(math.degrees(math.atan2(y, x))) > 45:
                continue
            f = tr.floor_z(x, y)
            if f is not None and f <= ref_floor + 0.03 and spot_ok(tr, x, y):
                spots.append((float(x), float(y)))
    return spots


def random_spot(rng, spots, now, min_dist=0.08):
    """A random allowed spot at least min_dist from where the cube is now."""
    far = [p for p in spots if math.hypot(p[0] - now[0], p[1] - now[1]) >= min_dist]
    return far[rng.integers(len(far))] if far else None


# ------------------------------------------------------------------ one episode
def run(tr, steps, rec, phase, call, *args):
    """Run one translator command, log it, and print it."""
    rec.phase = phase
    t = round(time.time() - rec.t0, 2)
    r = getattr(tr, call)(*args)
    steps.append({"t": t, "phase": phase, "call": call,
                  "args": [round(a * 100, 1) for a in args],     # cm
                  "ok": r.ok, "result": r.reason,
                  "end_xyz_cm": [round(v * 100, 1) for v in r.position]})
    print(f"    {call}({', '.join(f'{a*100:.1f}' for a in args)}): {r}")
    return r


def holding(tr):
    return tr.joints()[1] > tr.s["gripper_closed"] + tr.s["hold_threshold"]


def episode(tr, rec, folder, src, dst, label):
    """Pick the cube at src, put it down at dst. Returns True if it ended up released at dst."""
    os.makedirs(folder, exist_ok=True)
    steps = []
    info = {"label": label, "pick_xy_cm": [round(v * 100, 1) for v in src],
            "place_xy_cm": [round(v * 100, 1) for v in dst],
            "hover_above_floor_cm": HOVER * 100, "fps": FPS, "units": "cm in steps.json, m in states.jsonl",
            "start": time.strftime("%Y-%m-%d %H:%M:%S")}
    rec.start(folder)
    ok = False
    try:
        fx = tr.floor_z(*src)
        r = run(tr, steps, rec, "approach", "move_to", src[0], src[1], fx + HOVER)
        if r.ok:
            run(tr, steps, rec, "open", "set_gripper_open")
            rec.key("1_before_pick")
            run(tr, steps, rec, "pick", "pick")
            info["picked"] = holding(tr)
            if holding(tr):
                rec.key("2_after_pick")
                fd = tr.floor_z(*dst)
                r = run(tr, steps, rec, "carry", "move_to", dst[0], dst[1], fd + HOVER)
                if r.ok:
                    rec.key("3_before_release")
                    r = run(tr, steps, rec, "release", "put_down")
                    rec.key("4_after_release")
                    ok = r.ok
            else:
                print("    The cube was not picked up.")
    finally:
        rec.phase = "end"
        rec.stop()
        info.update(success=ok, end=time.strftime("%Y-%m-%d %H:%M:%S"),
                    frames=rec.n, seconds=round(time.time() - rec.t0, 1))
        json.dump(steps, open(os.path.join(folder, "steps.json"), "w"), indent=1)
        json.dump(info, open(os.path.join(folder, "episode.json"), "w"), indent=1)
    print(f"  {'saved' if ok else 'saved (FAILED)'}: {folder}  ({rec.n} frames)")
    return ok


def side_shift(xy, cm=None):
    """xy moved sideways around the base by cm (positive = counterclockwise)."""
    cm = PICK_SIDE_CM if cm is None else cm
    r, a = math.hypot(*xy), math.atan2(xy[1], xy[0])
    a += (cm / 100) / r
    return (r * math.cos(a), r * math.sin(a))


def step_aside(tr, xy, deg=25):
    """After letting go, move the open hand away from the cube: around the base,
    counterclockwise (seen from above) by about deg degrees, at hover height. If that is
    not allowed, try clockwise, then a smaller step. The next pick then starts from there
    and comes over to the cube, instead of going straight back down onto it."""
    r, a = math.hypot(*xy), math.atan2(xy[1], xy[0])
    for d in (deg, -deg, deg / 2, -deg / 2):
        x, y = r * math.cos(a + math.radians(d)), r * math.sin(a + math.radians(d))
        f = tr.floor_z(x, y)
        if f is None or tr.check_point((x, y, f + HOVER)):
            continue
        res = tr.move_to(x, y, f + HOVER)
        print(f"    step aside ({'counterclockwise' if d > 0 else 'clockwise'} {abs(d):.0f} deg): {res}")
        if res.ok:
            return True
    print("    could not step aside; picking from straight above")
    return False


def next_folder(root):
    os.makedirs(root, exist_ok=True)
    n = 0
    while os.path.exists(os.path.join(root, f"ep_{n:03d}")):
        n += 1
    return os.path.join(root, f"ep_{n:03d}")


def ask_to_place_cube(tr, x, y):
    """Hover the open jaws over (x, y) and wait until the person puts the cube there."""
    f = tr.floor_z(x, y)
    r = tr.move_to(x, y, f + HOVER)
    if not r.ok:
        print(f"  Cannot reach above ({x*100:.1f}, {y*100:.1f}) cm: {r}")
        return False
    tr.set_gripper(tr.s["gripper_open"])
    a = input(f"  Put the cube under the open jaws at ({x*100:.1f}, {y*100:.1f}) cm, centred between them.\n"
              "  Keep your hand clear, then press Enter (q + Enter to stop): ")
    return a.strip().lower() != "q"


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trips", type=int, default=8, help="how many pick-and-place trips (default 8)")
    ap.add_argument("--start", nargs=2, type=float, metavar=("X", "Y"), help="where you put the cube first, in cm")
    ap.add_argument("--record-return", action="store_true", help="also record the trips back to the start spot")
    ap.add_argument("--seed", type=int, default=None, help="random seed, to repeat the same spots")
    ap.add_argument("--camera", default=CAMERA)
    ap.add_argument("--out", default=os.path.join(HERE, "demos"))
    a = ap.parse_args()

    tr = Translator()

    def set_gripper_open():                     # as a command that returns a Result, for the log
        tr.set_gripper(tr.s["gripper_open"])
        return Result(True, "gripper open", tr.where()["xyz"])
    tr.set_gripper_open = set_gripper_open

    # spots (checked before anything moves)
    if a.start:
        start = (a.start[0] / 100, a.start[1] / 100)
        if not spot_ok(tr, *start):
            sys.exit("The start spot is outside the recorded safe area (or too close to something recorded high).")
    else:
        p = choose_pick_spot(tr)
        if p is None:
            sys.exit("No good start spot found; record more of the area in front, touching the table.")
        start = p[:2]
    spots = table_spots(tr, tr.floor_z(*start))
    if len(spots) < 2:
        sys.exit("Too few allowed spots on the table; record more of the table.")
    seed = a.seed if a.seed is not None else int(time.time())
    rng = np.random.default_rng(seed)
    print(f"Start spot: ({start[0]*100:.1f}, {start[1]*100:.1f}) cm. {len(spots)} allowed spots on the table. "
          f"Random seed {seed} (use --seed {seed} to repeat).")

    cam = Camera(a.camera)
    tr.connect()
    rec = Recorder(tr, cam)
    print("Connected. Moving to the ready pose.")
    print(" ", tr.ready())
    done, used = [], set()
    cube_at = start
    try:
        if not ask_to_place_cube(tr, *start):
            return
        for i in range(1, a.trips + 1):
            dst = random_spot(rng, [p for p in spots if p not in used] or spots, start)   # no repeats
            used.add(dst)
            if dst is None:
                print("No allowed spot far enough from the start spot.")
                break
            print(f"\nTrip {i}/{a.trips}: start spot -> ({dst[0]*100:.1f}, {dst[1]*100:.1f}) cm")
            f = next_folder(a.out)
            ok = episode(tr, rec, f, cube_at, dst, "start spot to a random spot")
            done.append((f, ok))
            if not ok:
                if holding(tr):                  # picked, but could not take it there
                    print("    put_down():", tr.put_down())
                print("  Put the cube back on the start spot to go on.")
                if not ask_to_place_cube(tr, *start):
                    break
                cube_at = start
                continue
            # bring the cube back to the start spot for the next trip
            print("  Bringing the cube back to the start spot" + (" (also recorded)." if a.record_return else "."))
            # pick it up where it was actually left (that can be a little off the target)
            left = side_shift(tr.last_release_xy)   # clear of the fixed jaw
            step_aside(tr, tr.last_release_xy)
            if a.record_return:
                f = next_folder(a.out)
                back = episode(tr, rec, f, left, start, "random spot back to the start spot")
                done.append((f, back))
            else:
                back = (tr.move_to(left[0], left[1], tr.floor_z(*left) + HOVER).ok
                        and (tr.set_gripper(tr.s["gripper_open"]) or True)
                        and tr.pick().ok and tr.place(*start).ok)
            if back:
                cube_at = side_shift(tr.last_release_xy)   # where it really is, clear of the fixed jaw
                step_aside(tr, tr.last_release_xy)
            if not back:
                if holding(tr):
                    print("    put_down():", tr.put_down())
                print("  The cube did not get back to the start spot.")
                if not ask_to_place_cube(tr, *start):
                    break
                cube_at = start
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        print(" ", tr.home())
        tr.disconnect()
        cam.close()
        print(f"\n{sum(ok for _, ok in done)} of {len(done)} episodes succeeded, saved in {a.out}")
        for f, ok in done:
            print(f"  {os.path.basename(f)}  {'ok' if ok else 'FAILED'}")

if __name__ == "__main__":
    main()

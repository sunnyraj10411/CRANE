"""The translator: Cartesian moves for the SO-101's jaw tips, checked against the
safety model before anything moves.

All positions are in meters, in the robot's own coordinates (forward kinematics),
the same coordinates as workspace_model.json.

    tr = Translator(); tr.connect()
    tr.move_to(0.25, 0.0, 0.05)       -> Result(ok=True, ...)  or  Result(ok=False, reason=...)
    (moves follow an arc around the base: reach, angle and height change evenly)
    tr.move_by(0.01, 0, -0.02)
    tr.pick(); tr.place(x, y); tr.home()
    tr.disconnect()

Translator(offline=True) plans and checks without a robot (for dry runs).
"""
import json, math, os, sys, time
from dataclasses import dataclass, field
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# the SO-101's joint limits (degrees), from its model
SO101_JOINT_LIMITS = {"shoulder_pan": (-110.0, 110.0), "shoulder_lift": (-100.0, 100.0),
                      "elbow_flex": (-96.8, 96.8), "wrist_flex": (-95.0, 95.0)}
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

SETTINGS = {
    "port": "/dev/serial/by-id/YOUR-ROBOT-PORT",
    "robot_id": "my_follower",
    "urdf": "~/lerobot/examples/phone_to_so100/SO101/so101_new_calib.urdf",
    "frame": "gripper_frame_link",
    "model": os.path.join(HERE, "workspace_model.json"),
    "joint_ranges": os.path.join(HERE, "workspace", "summary.json"),
    "down_pose": os.path.join(HERE, "down_pose.json"),
    # motion
    "speed": 0.03,               # m/s along straight lines
    "step": 0.005,               # plan a waypoint every 5 mm
    "hz": 30,                    # commands per second
    "max_relative_target": 15.0,   # LeRobot limit on command minus position; 10 was too little push to lift a held cube
    # checks
    "ik_tol": 0.005,             # IK must reach the point within 5 mm
    "tilt_tol_deg": 12.0,        # counts as "straight down" within this angle
    "max_tilt_deg": 60.0,        # where straight down is impossible, tilt at most this much
    "joint_margin_deg": 2.0,     # stay this far inside the joint limits
    "max_joint_jump_deg": 8.0,   # between neighbouring 5 mm waypoints
    "max_move": 0.05,            # largest single move_by
    "max_reach": 0.40,           # never further out than this, even if the recorded workspace
                                 # allows more (at full reach the arm sags: lower it if drops
                                 # or picks out there land low)
    "base_keepout": 0.09,        # never closer than this to the base's vertical axis
    "clearance": 0.03,           # normal moves stay this far above the recorded floor
    "travel_height": 0.10,       # moves longer than travel_over go up to at least this far
    "travel_over": 0.05,         #   above the highest floor on the way, across, then down
    "track_tol": 0.025,          # stop if the arm is this far off its planned path
    "follow_tol": 0.03,          # every tick: stop and hold where the arm is if the jaw tips are
    "follow_deg": 10.0,          #   this far (m) from the command, or a joint this far (deg)
    "joint_move_dps": 20.0,      # joint moves (ready, rest): no joint faster than this (deg/s)
    "comp_gain": 0.3,            # sag compensation: share of the joint error added each tick
    "comp_max_deg": 10.0,         #   and the most it may add to any joint
    "comp_learn_deg": 8.0,       #   only errors smaller than this are treated as sag
    "settle_s": 1.0,             # after a move, keep correcting for up to this long
    "arrive_tol": 0.015,         # a move counts as done only within this of the target
    "load_limit": 650,           # collision stop: a joint's |load| above this (0-1000; None = off)...
    "load_jump": 100,            # ...AND risen this much within the last load_jump_s seconds: a
    "load_jump_s": 0.3,          #   hit is sudden; the arm's own weight (stretching out) builds
                                 #   up slowly and can take the elbow past the limit with no hit
    "load_hard": 900,            # stop above this whatever the start (protects the servos)
    # gripper and pick
    "contact_zone": 0.045,       # pick: contact counts only when aiming below this height above the floor
    "release_tol": 0.012,        # put-down: let go only within this of the resting height
    "release_tries": 3,
    "rest_tol": 0.025,           # put-down: if it is held up (resting on the table), let go within this
    "seek_below": 0.005,         # put-down: aim this far below the expected resting height
    "release_contact_tol": 0.006,  # put-down: held up this much counts as resting (pick uses contact_tol)
    "rest_close": 0.010,         # put-down: held up within this of the expected height = resting, no test push
    "probe_depth": 0.02,         # put-down test: ask for this much lower than where the jaws are
    "probe_s": 0.5,              # put-down: how long to test "is it really resting?"
    "probe_moved": 0.004,        #   it was not resting if the jaws went down more than this          # put-down: tries to get down there before giving up (still holding)
    "stall_s": 0.4,              # contact needs the arm to have stopped going down for this long...
    "stall_mm": 2.0,             # ...i.e. moved down less than this many mm in that time
    "gripper_open": 60.0,
    "landed_on_object": 0.03,    # contact this far above the floor or more = landed ON the
                                 #   object (not the table): don't close, back off instead
    "gripper_closed": 0.0,
    "hold_threshold": 6.0,       # gripper stuck this far above closed = holding something
    "squeeze": 8.0,              # while holding, command the gripper this much past the object
    "gripper_step": 3.0,         # largest gripper command change per tick
    "pick_inward": 0.008,        # pick: the descent ends this far closer to the base than it starts
    "grasp_height": 0.025,       # jaw tips this far above the recorded floor when closing
    "pick_hover": 0.08,          # pick height: this far above the recorded floor (for the reach scan)
    "contact_tol": 0.010,        # on the way down to grasp: stop if the jaw tips stay this
                                 #   much ABOVE where they should be (held up by the table or
                                 #   the object); sideways lag or sag does not count
    "hover_height": 0.12,        # pick only starts from at most this far above the floor
    "lift_height": 0.10,         # after grasping, lift to this far above the floor
    "auto_tilt_forward": 0.01,   # auto tilt: the gripper must be able to go this far forward
    "approach_max": 0.05,        # approach: at most this far along the gripper per step
    "roll_max": 45.0,            # rotate: the jaws turn at most this far (deg) either way from
                                 #   their usual angle (a cube looks the same every 90 deg)
    "roll_step_max": 15.0,       # rotate: at most this far per action
    "grasp_seek_max": 0.12,      # grasp: go at most this far forward looking for the object
    "back_out": 0.03,            # grasp: after closing, back out at least this far along the gripper
    "grasp_lift": 0.06,          # grasp: then lift this far
}


@dataclass
class Result:
    ok: bool
    reason: str = ""
    position: list = field(default_factory=list)

    def __str__(self):
        p = ", ".join(f"{v*100:.1f}" for v in self.position)
        return f"{'done' if self.ok else 'REFUSED'}{': ' + self.reason if self.reason else ''}" + (f"  (now at {p} cm)" if p else "")


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rot_log(R):
    """Rotation vector (axis x angle, radians) of a rotation matrix."""
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    th = math.acos(c)
    if th < 1e-6:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th > math.pi - 1e-3:                       # near 180 degrees: use the symmetric part
        A = (R + np.eye(3)) / 2
        ax = A[:, np.argmax(np.diag(A))]
        return th * ax / np.linalg.norm(ax)
    return th * v / (2 * math.sin(th))


def rot_angle_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def wrap180(d):
    """An angle in degrees, brought to -180..180."""
    return (float(d) + 180.0) % 360.0 - 180.0


class Translator:
    def __init__(self, settings=None, offline=False):
        self.s = dict(SETTINGS, **(settings or {}))
        self.offline = offline
        self.robot = None
        self.model = json.load(open(self.s["model"]))
        self.ranges = self._load_ranges()
        down = json.load(open(self.s["down_pose"]))
        self.R_ref = np.array(down["R"])
        self.theta_ref = down["theta"]
        # the wrist roll servo's calibration may be shifted half a turn (calib_roll_shift.py)
        # so its one-turn range sits where the jaws can turn over clockwise; the arm model
        # keeps the old angles: readings and commands are converted at joints()/_send()
        self.roll_shift = float(down.get("roll_shift_deg", 0.0))
        self.roll = down["joints"]["wrist_roll"]
        self.roll_home = self.roll       # the usual jaw angle; rotate() changes self.roll
        self.rest_q = np.array([down["rest"][j] for j in ARM])
        self.ready_q = np.array([down["joints"][j] for j in ARM])   # the taught straight-down pose
        from lerobot.model.kinematics import RobotKinematics
        self.kin = RobotKinematics(urdf_path=os.path.expanduser(self.s["urdf"]),
                                   target_frame_name=self.s["frame"], joint_names=ARM)
        self.sim_q, self.sim_g = self.rest_q.copy(), self.s["gripper_closed"]   # used offline
        self.load_ok = True
        self.speed_scale = 1.0           # the agent sets 0.5 while holding something (slower)
        self.bias = np.zeros(5)          # sag compensation per joint (degrees), kept between moves
        self.last_tilt = 0.0
        self.seed_xyz, self.seed_q = self._load_seeds()

    def _load_ranges(self):
        """Joint limits for the IK: the SO-101's own joint limits (inside a small margin).
        The recorded workspace says where the gripper may GO, not which joint angles may be
        used, so it does not limit the joints. Once connected, the servos' calibrated
        ranges narrow these further (see _apply_servo_limits)."""
        m = self.s["joint_margin_deg"]
        return {j: (lo + m, hi - m) for j, (lo, hi) in SO101_JOINT_LIMITS.items()}

    def _load_seeds(self):
        """Recorded poses (position and joints), used as starting points for the IK."""
        path = os.path.join(os.path.dirname(self.s["joint_ranges"]), "points.jsonl")
        xyz, q = [], []
        try:
            for line in open(path):
                if '"xyz"' in line and '"joints"' in line:
                    r = json.loads(line)
                    xyz.append(r["xyz"]); q.append([r["joints"][j] for j in ARM])
        except OSError:
            print("Warning: no recorded poses found; IK starts only from the current pose.")
        return np.array(xyz).reshape(-1, 3), np.array(q).reshape(-1, 5)

    def nearest_seed(self, p):
        if len(self.seed_xyz) == 0:
            return None
        return self.seed_q[np.argmin(np.linalg.norm(self.seed_xyz - np.asarray(p), axis=1))].copy()

    # ------------------------------------------------------------------ robot
    def connect(self):
        from lerobot.robots.so_follower import SO101FollowerConfig
        try:
            from lerobot.robots import make_robot_from_config
        except ImportError:
            from lerobot.robots.utils import make_robot_from_config
        self.robot = make_robot_from_config(SO101FollowerConfig(
            port=self.s["port"], id=self.s["robot_id"], use_degrees=True,
            max_relative_target=float(self.s["max_relative_target"])))
        self.robot.connect(calibrate=False)
        self.offline = False
        self._apply_servo_limits()

    def _apply_servo_limits(self):
        """The servos refuse to go past the ends of their calibrated range, even where the
        arm was moved further by hand while recording the workspace. Keep the IK inside
        both, with a 3 degree margin. (LeRobot degrees: (raw - middle) * 360 / 4095.)"""
        try:
            cal = getattr(self.robot, "calibration", None) or self.robot.bus.calibration
        except Exception:
            cal = None
        if not cal:
            print("Warning: cannot read the servo calibration; using the SO-101's joint limits only.")
            return
        for j in ARM:
            if j == "wrist_roll" or j not in cal:
                continue
            c = cal[j]
            half = (c.range_max - c.range_min) / 2 * 360 / 4095
            lo, hi = -half + 3, half - 3
            rlo, rhi = self.ranges.get(j, (lo, hi))
            new = (max(rlo, lo), min(rhi, hi))
            if new != (rlo, rhi):
                print(f"  {j}: limited to {new[0]:.0f} .. {new[1]:.0f} deg by the servo's calibrated range")
            self.ranges[j] = new

    def disconnect(self):
        if self.robot:
            self.robot.disconnect()

    def joints(self):
        if self.offline:
            return self.sim_q.copy(), self.sim_g
        obs = self.robot.get_observation()
        q = np.array([obs[f"{j}.pos"] for j in ARM], dtype=float)
        q[4] = wrap180(q[4] - getattr(self, "roll_flip", 0.0) - self.roll_shift)   # the model's roll
        return q, float(obs["gripper.pos"])

    def _send(self, q, g):
        self.cmd_q = np.array(q, float)          # last arm command, sag correction included
        self.cmd_g = float(g)                    # last gripper command
        if self.offline:
            self.sim_q, self.sim_g = np.array(q, float), float(g)
            return
        a = {f"{j}.pos": float(v) for j, v in zip(ARM, q)}
        a["wrist_roll.pos"] = self.roll_servo(q[4]) + getattr(self, "roll_flip", 0.0)
        a["gripper.pos"] = float(g)
        self.robot.send_action(a)

    def _read_loads(self):
        """{joint: |load|} (0-1000), or None if the loads cannot be read."""
        if self.offline or not self.s["load_limit"] or not self.load_ok:
            return None
        try:
            loads = self.robot.bus.sync_read("Present_Load", normalize=False)
        except Exception as e:
            print(f"Warning: cannot read servo load ({e}); collision stop is off.")
            self.load_ok = False
            return None
        out = {}
        for name, v in loads.items():
            v = int(v)
            out[name] = abs(v - 1024 if v >= 1024 else v)   # bit 10 is the direction on STS servos
        return out

    def _load_too_high(self, hist=None):
        """A likely collision: a joint's load above load_limit AND risen load_jump within the
        last load_jump_s seconds (hist: this move's [(time, loads)], kept here), or above
        load_hard. Stretching the arm out raises the elbow load slowly, past the limit with
        no hit; a hit shows as a sudden rise."""
        loads = self._read_loads()
        if not loads:
            return None
        t = time.time()
        if hist is None:
            hist = []
        old = [l for (tt, l) in hist if t - tt <= self.s["load_jump_s"]]
        ref = hist[[i for i, (tt, _) in enumerate(hist) if t - tt <= self.s["load_jump_s"]][0]][1] \
            if old else (hist[-1][1] if hist else {})
        hist.append((t, loads))
        while hist and t - hist[0][0] > 2 * self.s["load_jump_s"]:
            hist.pop(0)
        for name, mag in loads.items():
            if mag > self.s["load_hard"]:
                return f"{name} load {mag}"
            if mag > self.s["load_limit"]:
                if name not in ref:
                    return f"{name} load {mag}"          # no earlier reading: as before
                jump = mag - ref[name]
                if jump > self.s["load_jump"]:
                    return f"{name} load {mag}, up {jump} in the last {self.s['load_jump_s']:.1f} s"
        return None

    # ------------------------------------------------------------------ geometry
    def fk(self, q):
        return np.asarray(self.kin.forward_kinematics(np.asarray(q, float)))

    def where(self):
        q, g = self.joints()
        p = self.fk(q)[:3, 3]
        f = self.floor_z(p[0], p[1])
        return {"xyz": p.round(4).tolist(), "gripper": round(g, 1),
                "height_above_floor_m": None if f is None else round(float(p[2] - f), 4)}

    def floor_z(self, x, y):
        """Lowest recorded height in the 3 cm square at (x, y), or None if that square
        was never recorded (= unsafe)."""
        c = self.model["cell_m"]
        v = self.model["cells"].get(f"{math.floor(x / c)},{math.floor(y / c)}")
        return None if v is None else v[0]

    def target_R(self, x, y):
        return rot_z(math.atan2(y, x) - self.theta_ref) @ self.R_ref

    def _solve(self, q_seed, p, R_t, w):
        """Damped least squares on the 4 pitch/pan joints (wrist roll fixed), using only
        forward kinematics. Minimises position error plus w x orientation error
        (w in meters per radian: 0 = position only). Joints stay within their limits."""
        q = np.asarray(q_seed, float).copy()
        q[4] = self.roll
        lo = np.array([self.ranges.get(j, (-180, 180))[0] for j in ARM[:4]])
        hi = np.array([self.ranges.get(j, (-180, 180))[1] for j in ARM[:4]])
        q[:4] = np.clip(q[:4], lo, hi)

        def residual(qq):
            T = self.fk(qq)
            return np.r_[T[:3, 3] - p, w * rot_log(R_t.T @ T[:3, :3])]

        for _ in range(80):
            r = residual(q)
            if np.linalg.norm(r[:3]) < self.s["ik_tol"] / 5 and (w == 0 or np.linalg.norm(r[3:]) < 1e-4):
                break
            J = np.zeros((6, 4))
            for k in range(4):                      # numerical Jacobian, 0.2 degree steps
                dq = q.copy(); dq[k] += 0.2
                J[:, k] = (residual(dq) - r) / 0.2
            if w == 0:
                J, r = J[:3], r[:3]
            step = -J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(len(r)), r)
            step = np.clip(step, -5.0, 5.0)         # at most 5 degrees per iteration
            q[:4] = np.clip(q[:4] + step, lo, hi)
        T = self.fk(q)
        return q, float(np.linalg.norm(T[:3, 3] - p)), rot_angle_deg(T[:3, :3], R_t)

    # ------------------------------------------------------------------ gripper pointing down
    def _down_axis(self, x, y):
        """(index of the gripper's pointing axis among the frame's columns, the direction
        it should have to point straight down at (x, y))."""
        R_t = self.target_R(x, y)
        k = int(np.argmin(R_t[2, :]))
        return k, R_t[:, k]

    def tipped_axis(self, x, y, deg):
        """The gripper's pointing direction at (x, y) tipped `deg` degrees from straight
        down toward outward (90 = level, pointing away from the base; negative = tipped
        toward the base). Tipped about the horizontal axis across the arm, like the arm
        itself can tip it (the pointing direction is not exactly in the arm's plane, so
        plain "outward" may be unreachable)."""
        k, down = self._down_axis(x, y)
        want = 1.0 if deg >= 0 else -1.0
        deg = abs(deg)
        a = math.atan2(y, x)
        axis = np.array([-math.sin(a), math.cos(a), 0.0])
        out = np.array([math.cos(a), math.sin(a), 0.0])
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        for sign in (1, -1):
            th = math.radians(deg) * sign
            v = (np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K) @ down
            if deg == 0 or (v @ out) * want > 0:
                return k, v / np.linalg.norm(v)
        return k, down

    def _solve_axis(self, q_seed, p, a_target, k, limits=True):
        """Jaw tips at p with the pointing axis (column k) along a_target. Only the pointing
        direction is constrained (not the turn about it), so with pan + three bending joints
        this is 4 equations for 4 joints: an exact solution exists wherever the arm can do
        it. Returns (q, position error m, axis error deg)."""
        q = np.asarray(q_seed, float).copy()
        q[4] = self.roll
        if limits:
            lo = np.array([self.ranges.get(j, (-180, 180))[0] for j in ARM[:4]])
            hi = np.array([self.ranges.get(j, (-180, 180))[1] for j in ARM[:4]])
        else:
            lo, hi = np.full(4, -180.0), np.full(4, 180.0)
        q[:4] = np.clip(q[:4], lo, hi)
        s = 0.1                                      # metres per unit of axis error

        def residual(qq):
            T = self.fk(qq)
            return np.r_[T[:3, 3] - p, s * (T[:3, k] - a_target)]

        for _ in range(100):
            r = residual(q)
            if np.linalg.norm(r[:3]) < 3e-4 and np.linalg.norm(r[3:]) < s * 5e-3:
                break
            J = np.zeros((6, 4))
            for i in range(4):
                dq = q.copy(); dq[i] += 0.2
                J[:, i] = (residual(dq) - r) / 0.2
            step = -np.linalg.solve(J.T @ J + 1e-7 * np.eye(4), J.T @ r)
            step = np.clip(step, -5.0, 5.0)
            q[:4] = np.clip(q[:4] + step, lo, hi)
        T = self.fk(q)
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(T[:3, k] @ a_target)))))
        return q, float(np.linalg.norm(T[:3, 3] - p)), ang

    def solve_axis_any(self, q_seed, p, a, k):
        """Joints with the jaw tips at p pointing along a (column k), from many starting
        guesses; the one closest to q_seed, or None."""
        p = np.asarray(p, float)
        seeds = [np.asarray(q_seed, float), self.nearest_seed(p), np.array(self.ready_q, float)]
        pan = math.degrees(math.atan2(p[1], p[0]))
        for lift in (-60.0, -20.0, 20.0, 60.0):
            for elbow in (-60.0, 0.0, 50.0, 90.0):
                for wrist in (-60.0, 0.0, 60.0):
                    seeds.append(np.array([pan, lift, elbow, wrist, self.roll]))
        best = None
        for seed in seeds:
            if seed is None:
                continue
            q, err, ang = self._solve_axis(seed, p, a, k)
            if err <= 0.003 and ang <= 3.0:
                d = float(np.max(np.abs(q[:4] - np.asarray(q_seed, float)[:4])))
                if best is None or d < best[1]:
                    best = (q, d)
        return None if best is None else best[0]

    def solve_down(self, q_seed, p, limits=True):
        """Joints that put the jaw tips at p with the gripper pointing straight down, from
        several starting guesses; the one closest to q_seed. (q or None, reason)."""
        p = np.asarray(p, float)
        k, a = self._down_axis(p[0], p[1])
        seeds = [np.asarray(q_seed, float), self.nearest_seed(p), np.array(self.ready_q, float)]
        pan = math.degrees(math.atan2(p[1], p[0]))
        for lift in (-40.0, 0.0, 40.0):
            for elbow in (-40.0, 20.0, 70.0):
                seeds.append(np.array([pan, lift, elbow, 60.0, self.roll]))
        best = None
        for seed in seeds:
            if seed is None:
                continue
            q, err, ang = self._solve_axis(seed, p, a, k, limits)
            if err <= 0.003 and ang <= 3.0:
                d = float(np.max(np.abs(q[:4] - np.asarray(q_seed, float)[:4])))
                if best is None or d < best[1]:
                    best = (q, d)
        if best:
            return best[0], ""
        if limits:
            # why not: is it a joint limit?
            q_free, _ = self.solve_down(q_seed, p, limits=False)
            if q_free is not None:
                out = [f"{j} {v:.0f} deg (allowed {self.ranges[j][0]:.0f}..{self.ranges[j][1]:.0f})"
                       for j, v in zip(ARM[:4], q_free[:4])
                       if j in self.ranges and not self.ranges[j][0] <= v <= self.ranges[j][1]]
                if out:
                    return None, "pointing straight down here needs " + ", ".join(out)
            return None, "the arm cannot point straight down here (out of its reach)"
        return None, "out of reach"

    def ik(self, q_seed, p, smooth=False):
        """Joints that put the jaw tips at p, pointing as close to straight down as the
        arm allows. Returns (q, reason). Where straight down is impossible, the gripper
        may tilt up to max_tilt_deg. smooth=True (used along a path) prefers the answer
        closest to q_seed, so the arm changes posture gradually instead of jumping."""
        p = np.asarray(p, float)
        R_t = self.target_R(p[0], p[1])
        seeds = [np.asarray(q_seed, float)]
        near = self.nearest_seed(p)
        if near is not None:
            seeds.append(near)
        cands, best_err = [], 1e9                        # (tilt, joint change, q)
        for seed in seeds:
            for w in (0.2, 0.05, 0.0):                   # how much pointing down matters
                q, err, tilt = self._solve(seed, p, R_t, w)
                best_err = min(best_err, err)
                if err <= self.s["ik_tol"]:
                    cands.append((tilt, float(np.max(np.abs(q[:4] - seeds[0][:4]))), q))
            ok = [c for c in cands if c[0] <= self.s["max_tilt_deg"]]
            if ok and (smooth or min(c[0] for c in ok) <= self.s["tilt_tol_deg"]):
                break                                    # no need to try the recorded pose
        ok = [c for c in cands if c[0] <= self.s["max_tilt_deg"]]
        if ok:
            if smooth:   # least tilt among the answers that need no sudden swing
                gentle = [c for c in ok if c[1] <= self.s["max_joint_jump_deg"]]
                pick = min(gentle, key=lambda c: c[0]) if gentle else min(ok, key=lambda c: c[1])
            else:
                pick = min(ok, key=lambda c: c[0])
            self.last_tilt = pick[0]
            return pick[2], ""
        if cands:
            return None, f"cannot point the gripper down enough here (needs {min(c[0] for c in cands):.0f} degrees of tilt)"
        return None, f"cannot reach this point (misses by {best_err*1000:.0f} mm)"

    # ------------------------------------------------------------------ safety model
    def check_point(self, p, pick=False):
        """Reason the jaw tips may not be at p, or '' if allowed. Safe means: a square you
        recorded, not lower than the lowest height you went there (plus clearance, except
        when picking), not higher than the highest point you reached."""
        x, y, z = (float(v) for v in p)
        r = math.hypot(x, y)
        if r < self.s["base_keepout"]:
            return f"too close to the base ({r*100:.0f} cm from its axis)"
        if r > self.s["max_reach"]:
            return f"too far out ({r*100:.0f} cm, limit {self.s['max_reach']*100:.0f} cm)"
        floor = self.floor_z(x, y)
        if floor is None:
            return "outside the recorded (safe) area"
        if z > self.model["z_max_m"]:
            return "too high"
        need = floor + (0.0 if pick else self.s["clearance"])
        if z < need - 1e-4:
            return f"too low ({(z - floor)*100:.1f} cm above the lowest recorded height here, minimum {(need - floor)*100:.1f} cm)"
        return ""

    def _too_low_by(self, p, pick=False):
        """How far below the lowest allowed height p is (0 if not too low)."""
        f = self.floor_z(p[0], p[1])
        if f is None:
            return 0.0
        return max(0.0, f + (0.0 if pick else self.s["clearance"]) - float(p[2]))

    # ------------------------------------------------------------------ planning and moving
    def plan_line(self, target, pick=False, start_q=None):
        """Joint waypoints along an arc to target, or (None, reason)."""
        target = np.asarray(target, float)
        q = np.asarray(start_q, float) if start_q is not None else self.joints()[0]
        start = self.fk(q)[:3, 3]
        # starting outside the limits (e.g. from the folded rest pose, or after drifting a
        # millimetre across the edge of a square recorded higher): moves that make it
        # better (go up, or back to allowed ground) are allowed even if they do not get
        # all the way out; moves that make it worse are not
        start_why = self.check_point(start, pick)
        escaping = start_why.startswith("too low")
        start_short = self._too_low_by(start, pick)
        why = self.check_point(target, pick)
        if why and not (escaping and why.startswith("too low")
                        and self._too_low_by(target, pick) < start_short - 1e-4):
            return None, why
        leaving_base = start_why.startswith("too close to the base")
        r_start = math.hypot(start[0], start[1])
        # follow an arc around the base (reach, angle and height change evenly) rather
        # than a straight line: a straight line across the front can cut close to the
        # base, where the arm has to fold and swing; for short moves the two are the same
        r0, a0 = math.hypot(start[0], start[1]), math.atan2(start[1], start[0])
        r1, a1 = math.hypot(target[0], target[1]), math.atan2(target[1], target[0])
        length = max(abs(r1 - r0), max(r0, r1) * abs(a1 - a0), abs(target[2] - start[2]))
        n = max(1, math.ceil(length / self.s["step"]))
        plan = []
        for i in range(1, n + 1):
            f = i / n
            r, a = r0 + (r1 - r0) * f, a0 + (a1 - a0) * f
            p = np.array([r * math.cos(a), r * math.sin(a), start[2] + (target[2] - start[2]) * f])
            why = self.check_point(p, pick)
            if why and escaping and why.startswith("too low") and self._too_low_by(p, pick) <= start_short + 1e-4:
                why = ""                               # not worse than where it started
            if why and leaving_base and why.startswith("too close to the base") and math.hypot(p[0], p[1]) >= r_start - 1e-4:
                why = ""
            if why:
                return None, f"the path passes a point that is {why}"
            q_new, why = self.ik(q, p, smooth=True)   # always stay close to the current posture
            if q_new is None:
                return None, why if i == n else f"on the way: {why}"
            if np.max(np.abs(q_new[:4] - q[:4])) > self.s["max_joint_jump_deg"]:
                return None, "the arm would swing suddenly on the way"
            plan.append(q_new)
            q = q_new
        return plan, ""

    def _compensate(self, want, now, learn_deg=None, clip=False):
        """Learn the sag: add part of each joint's error to its correction. Only small
        errors count (sag); a large error means the joint is still catching up, and
        learning from it would make the correction overshoot."""
        err = (np.asarray(want) - now)[:4]
        lim = learn_deg or self.s["comp_learn_deg"]
        if clip:      # standing still at the target: a big error is real sag (e.g. a held load)
            err = np.clip(err, -lim, lim); small = 1.0
        else:
            small = np.abs(err) < lim
        self.bias[:4] = np.clip(self.bias[:4] + self.s["comp_gain"] * err * small,
                                -self.s["comp_max_deg"], self.s["comp_max_deg"])

    def grip_target(self):
        """The gripper's commanded target. Arm moves keep sending this, not the measured
        opening: when the jaws hold an object they stop short of the target, and only a
        target beyond the object keeps them squeezing."""
        c = getattr(self, "cmd_g", None)
        return c if c is not None else self.joints()[1]

    def _execute(self, plan, g=None, speed=None, track_tol=None, learn=True, contact_tol=None,
                 learn_deg=None, settle=True, contact_below=None):
        """Send waypoints at the set speed, interpolating joints between them.

        The servos sag under the arm's weight (LeRobot runs them with a soft position
        gain), so each tick the joint error is measured and a small correction is added
        to the command (like the I term of a controller), limited to comp_max_deg.
        Stops and holds if a servo load spikes or the arm is too far off its path."""
        q0, g0 = self.joints()
        g = self.grip_target() if g is None else g
        ticks = max(1, round(self.s["step"] / ((speed or self.s["speed"]) * self.speed_scale) * self.s["hz"]))
        prev = q0
        self.last_waypoint = q0
        bias0 = self.bias.copy()               # correction before this move
        load0 = self._read_loads()             # recent loads: a hit shows as a sudden rise
        load_hist = [(time.time(), load0)] if load0 else []
        z_hist = []                            # measured tip heights, newest last
        stall_n = max(2, round(self.s["stall_s"] * self.s["hz"]))
        for q in plan:
            for t in range(1, ticks + 1):
                want = prev + (q - prev) * t / ticks
                self._send(want + self.bias, g)
                if self.offline:
                    continue
                time.sleep(1 / self.s["hz"])
                now, _ = self.joints()
                z_want = float(self.fk(want)[2, 3])
                z_now = float(self.fk(now)[2, 3])
                held_up = z_now - z_want if contact_tol is not None else 0.0
                in_zone = contact_below is None or z_want < contact_below
                # a real contact stops the arm; an arm that is only lagging behind its
                # command is still moving down. Count contact only when the tips have
                # gone down less than stall_mm over the last stall_s seconds.
                z_hist.append(z_now)
                stalled = (len(z_hist) > stall_n and
                           z_hist[-1 - stall_n] - z_now < self.s["stall_mm"] / 1000)
                if contact_tol is not None and held_up > contact_tol and in_zone and stalled:
                    # touched something: drop the correction learned while pressing on it,
                    # so the arm neither pushes nor falls when the contact goes away
                    self.bias = bias0
                    self._send(now + self.bias, g)
                    err = ", ".join(f"{j} {e:+.1f}" for j, e in zip(ARM[:4], (want - now)[:4]))
                    fix = ", ".join(f"{b:+.1f}" for b in self.bias[:4])
                    self.last_stop_info = f"joint error deg [{err}]; sag correction [{fix}]"
                    return f"stopped: touched something ({held_up*1000:.0f} mm above the planned height)"
                # don't learn while something may be holding the arm up (inside the
                # contact zone); above it, keep correcting so a slow arm still comes down
                if learn and not in_zone:            # above the contact zone: normal correction
                    self._compensate(want, now)
                elif learn and held_up < 0.003:
                    self._compensate(want, now, learn_deg)
                hit = self._load_too_high(load_hist)
                if hit:
                    self._send(now + self.bias, g)   # hold where it is (sag correction kept)
                    return f"stopped: possible collision ({hit})"
                lag = self._not_following(want, now)
                if lag:                              # the arm is not following the command:
                    self._send(now + self.bias, g)   #   stop at once, hold where it really is
                    return f"stopped: the arm is not following ({lag})"
            if not self.offline:               # is the arm where it should be?
                now, _ = self.joints()
                off = float(np.linalg.norm(self.fk(now)[:3, 3] - self.fk(q)[:3, 3]))
                if off > (track_tol or self.s["track_tol"]):
                    self._send(now + self.bias, g)   # hold where it is (sag correction kept)
                    return f"stopped: the arm is {off*1000:.0f} mm off its planned path"
            prev = q
            self.last_waypoint = q
        if not self.offline and learn and settle:   # settle on the final point
            end = self.fk(plan[-1])[:3, 3]
            t_end = time.time() + self.s["settle_s"]
            while time.time() < t_end:
                self._send(plan[-1] + self.bias, g)
                time.sleep(1 / self.s["hz"])
                now, _ = self.joints()
                self._compensate(plan[-1], now, clip=True)
                if np.linalg.norm(self.fk(now)[:3, 3] - end) < 0.003:
                    break
        return ""

    def _arc_xy(self, start, target, n=40):
        r0, a0 = math.hypot(start[0], start[1]), math.atan2(start[1], start[0])
        r1, a1 = math.hypot(target[0], target[1]), math.atan2(target[1], target[0])
        return [((r0 + (r1 - r0) * f) * math.cos(a0 + (a1 - a0) * f),
                 (r0 + (r1 - r0) * f) * math.sin(a0 + (a1 - a0) * f)) for f in np.linspace(0, 1, n)]

    def move_to(self, x, y, z, pick=False, speed=None):
        """Move the jaw tips to (x, y, z) along an arc around the base. Moves longer than
        travel_over go up to a safe travel height first, across, then down. The whole
        route is planned and checked before anything moves."""
        target = np.array([x, y, z], float)
        q, _ = self.joints()
        start = self.fk(q)[:3, 3]
        note = ""
        if not self.check_point(target, pick):
            q_t, why_t = self.goal_q(q, target)
            if q_t is None:
                # the arm cannot get there (e.g. high up close to the base): go to the
                # nearest place it can reach instead, or say where that would be
                alt, note = self.reachable_instead(q, target, start, pick)
                if alt is None:
                    return Result(False, f"{why_t}; {note}", start.tolist())
                target = alt
                x, y, z = (float(v) for v in alt)
        routes = [[target]]
        if self.check_point(start, pick).startswith("too low"):
            # starting below the allowed height (e.g. a grasp that could not lift): go straight
            # up to it first (only ever better), then on; the direct arc could cross worse ground
            f = self.floor_z(start[0], start[1])
            if f is not None:
                up = np.array([start[0], start[1], max(start[2], f + self.s["clearance"] + 0.01)])
                if up[2] > start[2] + 1e-3:
                    routes = [[up, target], [target]]
        if not pick and np.linalg.norm(target[:2] - start[:2]) > self.s["travel_over"]:
            floors = [f for f in (self.floor_z(*xy) for xy in self._arc_xy(start, target)) if f is not None]
            routes = []
            # travel high if possible; close to the base the gripper cannot point down when
            # high up, so try lower travel heights (never below 5 cm over the floor)
            for h in (self.s["travel_height"], 0.08, 0.06, 0.05):
                travel = max([start[2], z] + [f + h for f in floors])
                routes.append([np.array([start[0], start[1], travel]), np.array([x, y, travel]), target])
        first_why = ""
        for route in routes:
            plans, q_end, why = [], q, ""
            for wp in route:
                if np.linalg.norm(wp - self.fk(q_end)[:3, 3]) < 1e-4:
                    continue
                plan, why = self.plan_line(wp, pick, start_q=q_end)
                if plan is None:
                    break
                plans.append(plan)
                q_end = plan[-1]
            else:
                break                                  # this route is fine
            first_why = first_why or why
        else:
            # the arc routes failed (often only because the arm would have to change
            # posture quickly, e.g. near the base): try routes that change posture with
            # checked joint moves instead
            plans, why = self.plan_other_routes(q, target, pick)
            if plans is None:
                return Result(False, why or first_why, self.where()["xyz"])
        for plan in plans:
            why = self._execute(plan, speed=speed)
            if why:
                return Result(False, why, self.where()["xyz"])
        now = np.array(self.where()["xyz"])
        off = float(np.linalg.norm(now - target))
        if off > self.s["arrive_tol"]:
            return Result(False, f"did not reach the target ({off*1000:.0f} mm off)", now.tolist())
        return Result(True, note, now.tolist())

    def reachable_instead(self, q, target, start, pick=False):
        """For a target the arm cannot reach. Going up: the highest reachable point
        straight below it (go there). Otherwise: say where, at that height, the arm
        could be instead (further from or closer to the base). (point or None, note)."""
        x, y, z = (float(v) for v in target)
        if z > start[2] + 1e-3:
            for zz in np.arange(z - 0.01, start[2], -0.01):
                p = np.array([x, y, zz])
                if not self.check_point(p, pick) and self.goal_q(q, p)[0] is not None:
                    return p, (f"the asked height cannot be reached here; went {(z - zz)*100:.1f} cm "
                               "lower, the highest it can reach at this spot (further from the base "
                               "it can go higher)")
        r, a = math.hypot(x, y), math.atan2(y, x)
        for dr in (0.01, 0.02, 0.03, 0.04, 0.06, -0.01, -0.02, -0.03):
            rr = r + dr
            p = np.array([rr * math.cos(a), rr * math.sin(a), z])
            if not self.check_point(p, pick) and self.goal_q(q, p)[0] is not None:
                return None, (f"at this height the nearest reachable spot in that direction is "
                              f"{rr*100:.1f} cm out at angle {math.degrees(a):+.0f} deg "
                              f"({'further from' if dr > 0 else 'closer to'} the base)")
        return None, "nothing reachable nearby at this height; try lower"

    # ------------------------------------------------------------------ other routes
    def goal_q(self, q_from, p):
        """A pose that reaches p (pointing down as far as possible), the one closest to
        q_from among a few starting guesses. (q, reason)."""
        best, why = None, ""
        for seed in (q_from, np.array(self.ready_q, float)):
            qg, w = self.ik(seed, p)
            if qg is None:
                why = why or w
                continue
            if best is None or np.max(np.abs(qg[:4] - q_from[:4])) < np.max(np.abs(best[:4] - q_from[:4])):
                best = qg
        return best, why

    def joint_path(self, q_from, q_to, pick=False):
        """Waypoints moving all joints together from q_from to q_to, small enough that
        the jaw tips move about one step (5 mm) between waypoints and no joint more than
        2 degrees. Every waypoint is checked against the safe area (a start that is
        already too low may pass points that are not worse). (plan, reason)."""
        q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
        start = self.fk(q_from)[:3, 3]
        escaping = self.check_point(start, pick).startswith("too low")
        start_short = self._too_low_by(start, pick)
        n = max(1, int(np.ceil(np.max(np.abs(q_to - q_from)[:4]) / 2.0)))
        for _ in range(6):
            plan = [q_from + (q_to - q_from) * k / n for k in range(1, n + 1)]
            pts = [start] + [self.fk(qq)[:3, 3] for qq in plan]
            if max(np.linalg.norm(b - a) for a, b in zip(pts, pts[1:])) <= 2 * self.s["step"]:
                break
            n *= 2
        for qq, p in zip(plan, pts[1:]):
            why = self.check_point(p, pick)
            if why and escaping and why.startswith("too low") and self._too_low_by(p, pick) <= start_short + 1e-4:
                why = ""
            if why:
                return None, f"the way there passes a point that is {why}"
        return plan, ""

    def plan_other_routes(self, q, target, pick=False):
        """Routes tried when the arc routes fail, in order: (1) one checked joint move to
        the target; (2) straight up to a safe height, a joint move across, then down;
        (3) through the pose above the ready pose (always reachable), then to the target.
        Returns (list of plans, reason)."""
        q = np.asarray(q, float)
        start = self.fk(q)[:3, 3]
        why_t = self.check_point(target, pick)
        if why_t and not (self.check_point(start, pick).startswith("too low") and why_t.startswith("too low")
                          and self._too_low_by(target, pick) < self._too_low_by(start, pick) - 1e-4):
            return None, why_t                         # the target itself is not allowed
        q_goal, why = self.goal_q(q, target)
        if q_goal is None:
            return None, why
        # (1) one joint move
        plan, why1 = self.joint_path(q, q_goal, pick)
        if plan is not None:
            return [plan], ""
        # (2) up, across, down
        floors = [f for f in (self.floor_z(*xy) for xy in self._arc_xy(start, target)) if f is not None]
        travel = min(self.model["z_max_m"] - 0.01,
                     max([start[2], target[2]] + [f + self.s["travel_height"] for f in floors]))
        for travel_z in (travel, (travel + max(start[2], target[2])) / 2):
            up_p = np.array([start[0], start[1], travel_z])
            dn_p = np.array([target[0], target[1], travel_z])
            up, _ = self.plan_line(up_p, pick, start_q=q)
            if up is None:
                q_up, _ = self.goal_q(q, up_p)
                up = self.joint_path(q, q_up, pick)[0] if q_up is not None else None
            if up is None:
                continue
            q_dn, _ = self.goal_q(up[-1], dn_p)
            if q_dn is None:
                continue
            across, _ = self.joint_path(up[-1], q_dn, pick)
            if across is None:
                continue
            down, _ = self.plan_line(target, pick, start_q=across[-1])
            if down is None:
                q_t, _ = self.goal_q(across[-1], target)
                down = self.joint_path(across[-1], q_t, pick)[0] if q_t is not None else None
            if down is not None:
                return [up, across, down], ""
        # (3) through the pose above the ready pose
        r = self.fk(np.array(self.ready_q, float))[:3, 3]
        f = self.floor_z(r[0], r[1])
        via = np.array([r[0], r[1], (f if f is not None else r[2]) + self.s["travel_height"]])
        q_via, _ = self.goal_q(np.array(self.ready_q, float), via)
        if q_via is not None:
            a, _ = self.joint_path(q, q_via, pick)
            if a is not None:
                q_goal2, _ = self.goal_q(q_via, target)
                if q_goal2 is not None:
                    b, _ = self.joint_path(q_via, q_goal2, pick)
                    if b is not None:
                        return [a, b], ""
        return None, why1 or "no safe way there was found"

    def move_by(self, dx, dy, dz):
        d = np.array([dx, dy, dz], float)
        if np.linalg.norm(d) > self.s["max_move"] + 1e-9:
            return Result(False, f"move too large ({np.linalg.norm(d)*100:.1f} cm, limit {self.s['max_move']*100:.0f} cm)",
                          self.where()["xyz"])
        p = np.array(self.where()["xyz"]) + d
        return self.move_to(*p)

    def set_gripper(self, target, seconds=0.6, step=None):
        # keep commanding the arm exactly where it was last sent (sag correction included);
        # re-sending the measured, slightly sagged position would make the arm dip and
        # then jump back at the next move
        q = self.cmd_q if getattr(self, "cmd_q", None) is not None else self.joints()[0]
        g = self.joints()[1]
        # move the command at most gripper_step per tick and never more than 8 ahead of
        # where the jaws actually are: the gripper servo is slow, and a bigger lead only
        # makes LeRobot clamp the command (and print a warning for every tick)
        cmd = g
        t_end = time.time() + seconds + 1.0
        while True:
            now_g = g if self.offline else self.joints()[1]
            st = self.s["gripper_step"] if step is None else step
            step_now = float(np.clip(target - cmd, -st, st))
            cmd = (float(np.clip(cmd + step_now, now_g - 8.0, now_g + 8.0)) if not self.offline
                   else cmd + step_now)
            self._send(q, cmd)
            if self.offline:
                if abs(cmd - target) < 1e-6:
                    break
                continue
            time.sleep(1 / self.s["hz"])
            if abs(cmd - target) < 0.5 or time.time() > t_end:
                break
        if not self.offline:
            time.sleep(0.4)
        return self.joints()[1]

    # ------------------------------------------------------------------ maneuvers
    def tilt_deg(self, q=None):
        """How far the gripper points away from straight down (degrees)."""
        q = self.joints()[0] if q is None else q
        T = self.fk(q)
        R_t = self.target_R(T[0, 3], T[1, 3])
        k = int(np.argmin(R_t[2, :]))                  # the gripper's pointing axis
        return math.degrees(math.acos(max(-1.0, min(1.0, float(T[:3, k] @ R_t[:, k])))))

    def signed_tilt(self, q=None):
        """tilt_deg with a sign: positive when the jaws point outward (away from the base),
        negative when they point back toward the base."""
        q = self.joints()[0] if q is None else q
        T = self.fk(q)
        k, _ = self._down_axis(T[0, 3], T[1, 3])
        out = np.array([T[0, 3], T[1, 3], 0.0]) / max(math.hypot(T[0, 3], T[1, 3]), 1e-6)
        t = self.tilt_deg(q)
        if t < 0.5:
            return 0.0
        return t if T[:3, k] @ out >= 0 else -t

    def point_down(self):
        """Turn the gripper to point straight down while keeping the jaw tips where they
        are. The end pose is solved with "pointing down" as a hard condition
        (solve_down); the turn is done a few degrees at a time, each step solved from the
        previous one with the tips held in place, and checked against the safe area."""
        q, _ = self.joints()
        if self.tilt_deg(q) <= self.s["tilt_tol_deg"]:
            return Result(True, "", self.where()["xyz"])
        p = self.fk(q)[:3, 3].copy()
        q_end, why = self.solve_down(q, p)
        if q_end is None:
            return Result(False, f"cannot point the gripper straight down here: {why}"
                                 + self.reach_text(p[0], p[1]), p.tolist())
        k, a_end = self._down_axis(p[0], p[1])
        a0 = self.fk(q)[:3, k]
        ang = math.acos(max(-1.0, min(1.0, float(a0 @ a_end))))
        n = max(2, int(math.ceil(math.degrees(ang) / 3)))
        plan, qq = [], q
        for i in range(1, n + 1):
            f = i / n
            # direction part of the way from a0 to a_end (spherical interpolation)
            a_i = (math.sin((1 - f) * ang) * a0 + math.sin(f * ang) * a_end) / max(math.sin(ang), 1e-9)
            qi, err, _ = self._solve_axis(qq, p, a_i / np.linalg.norm(a_i), k)
            if err > 0.003:
                qi = q_end if i == n else None
            if qi is None:
                break
            seg, why = self.joint_path(qq, qi, pick=True)
            if seg is None:
                return Result(False, f"cannot turn the gripper straight down here: {why}", p.tolist())
            plan += seg
            qq = qi
        if not plan or self.tilt_deg(qq) > self.s["tilt_tol_deg"]:
            # the step-by-step turn did not get there: go straight to the solved pose
            seg, why = self.joint_path(q, q_end, pick=True)
            if seg is None:
                return Result(False, f"cannot turn the gripper straight down here: {why}", p.tolist())
            plan = seg
        why = self._execute(np.array(plan), speed=0.02)
        return Result(not why, why or "", self.where()["xyz"])

    # ------------------------------------------------------------------ straight-down reach
    def down_reach(self, angle):
        """At this angle around the base (radians), from how far to how far out (m) the
        gripper can point straight down at pick height (hover_height_pick above the
        recorded floor), within the joint limits. Scanned outward and inward from a good
        spot, each step starting from the last solution (fast). (r_min, r_max) or None."""
        key = round(math.degrees(angle) / 5)
        cache = self.__dict__.setdefault("_reach_cache", {})
        if key in cache:
            return cache[key]
        h = self.s["pick_hover"]

        def point(r):
            x, y = r * math.cos(angle), r * math.sin(angle)
            f = self.floor_z(x, y)
            return None if f is None else np.array([x, y, f + h])

        k = None
        q0 = None
        for r in (0.20, 0.18, 0.22, 0.16, 0.24):           # a starting point that works
            p = point(r)
            if p is not None:
                q0, _ = self.solve_down(np.array(self.ready_q, float), p)
                if q0 is not None:
                    r_start = r
                    break
        if q0 is None:
            cache[key] = None
            return None
        k, _ = self._down_axis(math.cos(angle), math.sin(angle))
        found = {}
        for direction in (+1, -1):
            q, r = q0, r_start
            while 0.08 <= r + direction * 0.01 <= self.s["max_reach"]:
                r2 = r + direction * 0.01
                p = point(r2)
                if p is None:
                    break
                _, a = self._down_axis(p[0], p[1])
                q2, err, ang = self._solve_axis(q, p, a, k)
                if err > 0.003 or ang > 3:
                    q2, _ = self.solve_down(q, p)
                    if q2 is None:
                        break
                q, r = q2, r2
            found[direction] = r
        cache[key] = (found[-1], found[+1])
        return cache[key]

    def reach_text(self, x, y):
        rr = self.down_reach(math.atan2(y, x))
        if not rr:
            return ""
        return (f" (at this angle, straight-down picks work from {rr[0]*100:.0f} to {rr[1]*100:.0f} cm "
                "out)")

    # ------------------------------------------------------------------ moving with a fixed direction
    def _axis_line(self, q, p_to, a, k, step=0.005):
        """Waypoints moving the jaw tips in a straight line to p_to while the gripper keeps
        pointing along a (column k). Every waypoint checked (down to the recorded floor
        allowed, as for picks). (plan, q_end) or (None, reason)."""
        p0 = self.fk(q)[:3, 3]
        n = max(1, int(math.ceil(np.linalg.norm(np.asarray(p_to) - p0) / step)))
        plan = []
        for i in range(1, n + 1):
            pi = p0 + (np.asarray(p_to) - p0) * i / n
            qi, err, ang = self._solve_axis(q, pi, a, k)
            if err > 0.003 or ang > 5:
                return None, "cannot keep the gripper in that direction along the way"
            seg, why = self.joint_path(q, qi, pick=True)
            if seg is None:
                return None, why
            plan += seg
            q = qi
        return plan, q

    def _turn_to(self, q, a_end, k, q_end=None):
        """Waypoints turning the gripper's pointing direction to a_end while the jaw tips
        stay where they are (a few degrees at a time). (plan, q_end) or (None, reason)."""
        p = self.fk(q)[:3, 3].copy()
        a0 = self.fk(q)[:3, k]
        ang = math.acos(max(-1.0, min(1.0, float(a0 @ a_end))))
        n = max(2, int(math.ceil(math.degrees(ang) / 3)))
        plan, qq = [], q
        for i in range(1, n + 1):
            f = i / n
            a_i = (math.sin((1 - f) * ang) * a0 + math.sin(f * ang) * a_end) / max(math.sin(ang), 1e-9)
            qi, err, _ = self._solve_axis(qq, p, a_i / np.linalg.norm(a_i), k)
            if err > 0.003:
                if i == n and q_end is not None:
                    qi = q_end
                else:
                    return None, "cannot turn the gripper that far here"
            seg, why = self.joint_path(qq, qi, pick=True)
            if seg is None:
                return None, why
            plan += seg
            qq = qi
        return plan, qq

    # ------------------------------------------------------------------ any direction
    def _graspable(self, q, a, k):
        """From pose q (pointing along a), can the jaws move a little forward and back out
        along the gripper, as grasp needs?"""
        p = self.fk(q)[:3, 3]
        return (self._axis_line(q, p + a * self.s["auto_tilt_forward"], a, k)[0] is not None and
                self._axis_line(q, p - a * self.s["back_out"], a, k)[0] is not None)

    def auto_tilt(self, q=None):
        """The tilt closest to straight down (5 degree steps; outward up to 90, toward the
        base up to 45) at which the gripper
        can point where the jaw tips are now AND still move forward and back out along that
        direction (room to grasp). (tilt_deg, joints) or (None, None)."""
        q = self.joints()[0] if q is None else np.asarray(q, float)
        p = self.fk(q)[:3, 3].copy()
        prev = q
        order = [0] + [t for d in range(5, 91, 5) for t in (d, -d) if t >= -45]
        for slow in (False, True):
            for t in order:
                k, a = self.tipped_axis(p[0], p[1], t)
                if slow:
                    qt = self.solve_axis_any(q, p, a, k)
                else:                                 # fast: start from the last solution
                    qt = None
                    for seed in (prev, q):
                        qq, err, ang = self._solve_axis(seed, p, a, k)
                        if err <= 0.003 and ang <= 3.0:
                            qt = qq
                            break
                if qt is None:
                    continue
                prev = qt
                if self._graspable(qt, a, k):
                    return t, qt
        return None, None

    def orient(self, tilt_deg, q_end=None):
        """Turn the gripper to point tilt_deg from straight down toward outward (0 = down,
        90 = level, pointing away from the base) while the jaw tips stay where they are."""
        q, _ = self.joints()
        p = self.fk(q)[:3, 3].copy()
        k, a = self.tipped_axis(p[0], p[1], tilt_deg)
        if math.degrees(math.acos(max(-1.0, min(1.0, float(self.fk(q)[:3, k] @ a))))) <= 3:
            return Result(True, "", p.tolist())
        if q_end is None:
            q_end = self.solve_axis_any(q, p, a, k)
        if q_end is None:
            return Result(False, f"cannot point the gripper {tilt_deg:.0f} deg from straight down here "
                                 "(out of the arm's reach with that direction)", p.tolist())
        plan, why = self._turn_to(q, a, k, q_end=q_end)
        if plan is None:
            plan, why = self.joint_path(q, q_end, pick=True)
            if plan is None:
                return Result(False, f"cannot turn the gripper to that direction here: {why}", p.tolist())
        why = self._execute(np.array(plan), speed=0.02)
        return Result(not why, why or "", self.where()["xyz"])

    def _axis(self, q):
        """(k, a): the column of the gripper's frame that is its pointing axis, and that
        axis now (a unit vector, where the jaws point)."""
        p = self.fk(q)[:3, 3]
        k, _ = self._down_axis(p[0], p[1])
        return k, self.fk(q)[:3, k].copy()

    def jaw_axes(self, q=None):
        """(across, along) unit vectors of the gripper's own frame at pose q: across = the
        frame axis closest to sideways (perpendicular to the arm's vertical plane, + toward
        counterclockwise / the robot's left), along = the third axis (pointing x across),
        lying in the jaw plane. The wrist camera is fixed to the gripper, so moves along these
        always shift the picture the same way, whatever the tilt or base angle."""
        q = np.asarray(self.joints()[0] if q is None else q, float)
        T = self.fk(q)
        k, a = self._axis(q)
        # which frame axis is "across" is decided with the jaws at their usual angle, then
        # kept: after rotate() the axes turn with the jaws (and the camera), as they should
        q0 = q.copy()
        q0[4] = self.roll_home
        T0 = self.fk(q0)
        ang = math.atan2(T0[1, 3], T0[0, 3])
        side = np.array([-math.sin(ang), math.cos(ang), 0.0])
        others = [i for i in range(3) if i != k]
        i = max(others, key=lambda j: abs(float(T0[:3, j] @ side)))
        across = T[:3, i] * (1.0 if T0[:3, i] @ side >= 0 else -1.0)
        along = np.cross(a, across)
        return across / np.linalg.norm(across), along / np.linalg.norm(along)

    def roll_offset(self):
        """How far (deg) the jaws are turned from their usual angle."""
        return float(self.roll - self.roll_home)

    def rotate(self, deg):
        """Turn the jaws (wrist roll) deg degrees, staying within roll_max of their usual
        angle; nothing else moves. Later moves keep the new angle (the IK holds the roll at
        self.roll). The jaw tips may shift a little, so the pose is checked like any move."""
        q, _ = self.joints()
        lo, hi = self.roll_home - self.s["roll_max"], self.roll_home + self.s["roll_max"]
        new = float(np.clip(self.roll + deg, lo, hi))
        note = ""
        if abs(new - (self.roll + deg)) > 0.05:
            note = (f" (limited: the jaws turn at most {self.s['roll_max']:.0f} deg either way from "
                    f"their usual angle)")
        if abs(new - self.roll) < 0.2:
            return Result(False, "the jaws cannot turn further that way" + note,
                          self.fk(q)[:3, 3].tolist())
        q_new = np.asarray(q, float).copy()
        q_new[4] = new
        plan, why = self.joint_path(q, q_new, pick=True)
        if plan is None:
            return Result(False, f"cannot turn the jaws here ({why})", self.fk(q)[:3, 3].tolist())
        done = new - self.roll
        self.roll = new
        why = self._execute(np.array(plan), speed=0.02)
        return Result(not why, (why or f"jaws turned {done:+.0f} deg (now {self.roll_offset():+.0f} "
                                        f"deg from their usual angle)") + note, self.where()["xyz"])

    def roll_servo(self, model_roll):
        """The wrist roll servo's reading for a model roll (see roll_shift)."""
        return wrap180(model_roll + self.roll_shift)

    def roll_range(self):
        """The wrist roll servo's calibrated range (LeRobot deg), or about a full turn if
        unknown. The servo measures one turn only: it cannot be sent across the ends."""
        try:
            cal = getattr(self.robot, "calibration", None) or self.robot.bus.calibration
            c = cal["wrist_roll"]
            half = (c.range_max - c.range_min) / 2 * 360 / 4095
            return -half + 3, half - 3
        except Exception:
            return -177.0, 177.0

    def set_roll_flip(self, new, dps=60.0):
        """Spin the jaws about their own axis so the wrist roll servo sits `new` degrees from
        where the arm model has it (e.g. +180: the jaws turned half a turn, camera under).
        The kinematic model's wrist frame does not follow a half turn of the roll (it would
        think the jaws point up), so the model keeps the usual roll and only the command sent
        to the servo, and the reading back, are offset: the jaw tips and the direction they
        point stay the same. Spins at dps, checking the load every tick. '' or why it stopped
        (holding where it got to)."""
        old = getattr(self, "roll_flip", 0.0)
        if abs(new - old) < 0.5:
            return ""
        q_model = self.cmd_q.copy() if getattr(self, "cmd_q", None) is not None else self.joints()[0]
        g = self.grip_target()
        lo, hi = self.roll_range()
        servo = self.roll_servo(q_model[4]) + new
        if not lo <= servo <= hi:
            return (f"the wrist cannot turn there (servo {servo:.0f} deg; its range is "
                    f"{lo:.0f} to {hi:.0f})")
        n = max(1, int(abs(new - old) / dps * self.s["hz"]))
        hist = []
        if not self.offline:
            l0 = self._read_loads()
            hist = [(time.time(), l0)] if l0 else []
        for k in range(1, n + 1):
            f = 0.5 - 0.5 * math.cos(math.pi * k / n)
            self.roll_flip = old + (new - old) * f
            self._send(q_model, g)
            if self.offline:
                continue
            time.sleep(1 / self.s["hz"])
            hit = self._load_too_high(hist)
            if hit:
                now = self.robot.get_observation()["wrist_roll.pos"]
                self.roll_flip = float(now - self.roll_servo(q_model[4]))   # hold where it is
                self._send(q_model, g)
                return f"stopped: possible collision ({hit})"
        self.roll_flip = float(new)
        if not self.offline:
            time.sleep(0.3)
        return ""

    def reset_roll(self):
        """Back to the usual jaw angle for later moves (used before survey and look)."""
        self.roll = self.roll_home

    def nudge(self, across, along):
        """Move the jaw tips across (m, + toward the robot's left side of the jaws) and along
        (m) the gripper's own frame, keeping its direction. Every waypoint checked against the
        safe area (down to the recorded floor allowed)."""
        q, _ = self.joints()
        p = self.fk(q)[:3, 3].copy()
        k, a = self._axis(q)
        ac, al = self.jaw_axes(q)
        d = ac * across + al * along
        dist = float(np.linalg.norm(d))
        if dist < 1e-4:
            return Result(True, "", p.tolist())
        plan, why = self._axis_line(q, p + d, a, k)
        if plan is None:
            u = d / dist
            best = 0.0
            for s in np.arange(0.002, dist + 1e-9, 0.002):
                if self._axis_line(q, p + u * s, a, k)[0] is None:
                    break
                best = s
            if best < 0.002:
                return Result(False, f"cannot nudge that way here ({why})", p.tolist())
            plan, _ = self._axis_line(q, p + u * best, a, k)
            why = self._execute(np.array(plan), speed=0.015)
            return Result(not why, (why or "") + f" (could only go {best*100:.1f} of {dist*100:.1f} cm)",
                          self.where()["xyz"])
        why = self._execute(np.array(plan), speed=0.015)
        return Result(not why, why or "", self.where()["xyz"])

    def _axis_max(self, q, p, a, k, dist):
        """How far (m, up to dist) the jaw tips can go from p along a, in 5 mm steps."""
        best = 0.0
        for d in np.arange(0.005, dist + 1e-9, 0.005):
            if self._axis_line(q, p + a * d, a, k)[0] is None:
                break
            best = d
        return best

    def _contact_zone_top(self, p_from, p_to):
        """Contact counts only when aiming below this height: contact_zone above the highest
        recorded surface along the way (as for straight-down picks). Higher up, the arm only
        lags (sag) and keeps learning its correction."""
        fs = [self.floor_z(*(p_from + (p_to - p_from) * f)[:2]) for f in np.linspace(0, 1, 11)]
        fs = [v for v in fs if v is not None]
        return (max(fs) if fs else float(p_to[2])) + self.s["contact_zone"]

    def approach(self, dist):
        """Move the jaw tips dist metres along the direction the gripper points (negative =
        back), keeping that direction. Every waypoint is checked against the safe area
        (down to the recorded floor allowed); going forward it stops early if the jaws
        touch something."""
        q, _ = self.joints()
        p = self.fk(q)[:3, 3].copy()
        k, a = self._axis(q)
        plan, q_f = self._axis_line(q, p + a * dist, a, k)
        if plan is None:
            best = self._axis_max(q, p, a * (1 if dist >= 0 else -1), k, abs(dist))
            way = "forward" if dist >= 0 else "back"
            why = ("the arm is at the end of its range that way with this tilt; try another tilt "
                   "or come from another position" if best == 0 else q_f)
            return Result(False, f"cannot go {abs(dist)*100:.1f} cm {way} along the gripper here "
                                 f"({why}); at most {best*100:.1f} cm", p.tolist())
        down = dist > 0 and a[2] < -0.3                # going toward the table: watch for contact
        why = self._execute(np.array(plan), speed=0.015,
                            contact_tol=self.s["contact_tol"] if down else None,
                            learn_deg=2.0 if down else None,
                            contact_below=self._contact_zone_top(p, p + a * dist))
        if why.startswith("stopped: touched"):
            return Result(False, why + " (stopped there)", self.where()["xyz"])
        return Result(not why, why or "", self.where()["xyz"])

    def grasp_depth(self, q=None):
        """How far (m) the jaw tips can go forward along the gripper from pose q before they
        are grasp_height above the recorded surface (where the demo closed), at most
        grasp_seek_max; and whether that point was reached (False = stopped by the limit)."""
        q = self.joints()[0] if q is None else q
        p = self.fk(q)[:3, 3]
        k, a = self._axis(q)
        for d in np.arange(0.0, self.s["grasp_seek_max"] + 1e-9, 0.005):
            x, y, z = p + a * d
            f = self.floor_z(x, y)
            if f is not None and z - f <= self.s["grasp_height"] + 1e-4:
                return float(d), True
        return float(self.s["grasp_seek_max"]), False

    def depth_to(self, height, q=None):
        """How far (m) the jaw tips can go forward along the gripper from pose q before they
        are height (m) above the recorded surface, at most grasp_seek_max; and whether that
        point was reached (False = stopped by the limit). grasp_depth with another height."""
        q = self.joints()[0] if q is None else q
        p = self.fk(q)[:3, 3]
        k, a = self._axis(q)
        for d in np.arange(0.0, self.s["grasp_seek_max"] + 1e-9, 0.005):
            x, y, z = p + a * d
            f = self.floor_z(x, y)
            if f is not None and z - f <= height + 1e-4:
                return float(d), True
        return float(self.s["grasp_seek_max"]), False

    def press(self, press_height):
        """Push something (a button) with the closed jaws: close them, go forward along the
        gripper until the jaw tips are press_height (m) above the recorded surface or they
        meet resistance (a touch or the load stop), then back out to where it started."""
        q, g = self.joints()
        if g > self.s["gripper_closed"] + 5:
            self.set_gripper(self.s["gripper_closed"], seconds=0.6)
        q, _ = self.joints()
        p = self.fk(q)[:3, 3].copy()
        k, a = self._axis(q)
        depth, reached = self.depth_to(press_height, q)
        if depth < 0.003:
            return Result(False, "already at the press depth here: back off first", p.tolist())
        plan, _ = self._axis_line(q, p + a * depth, a, k)
        note = ""
        if plan is None:
            d = self._axis_max(q, p, a, k, depth)
            if d < 0.005:
                return Result(False, "cannot move forward along the gripper here", p.tolist())
            plan, _ = self._axis_line(q, p + a * d, a, k)
            note = f" (could only go {d*100:.1f} of {depth*100:.1f} cm)"
        end = self.fk(plan[-1])[:3, 3]
        why = self._execute(np.array(plan), speed=0.015, contact_tol=self.s["contact_tol"],
                            learn_deg=2.0, settle=False, contact_below=self._contact_zone_top(p, end))
        went = float(np.linalg.norm(np.array(self.where()["xyz"]) - p))
        if why and not (why.startswith("stopped: touched") or "collision" in why):
            how = f"stopped ({why})"
        elif why:
            how = "met resistance (pressed)"
        else:
            how = "reached the press depth" if reached else "went the full distance"
        q2 = self.joints()[0]
        back, _ = self._axis_line(q2, p, a, k)
        if back is not None:
            self._execute(np.array(back), speed=0.02)
        return Result(True, f"pushed: went {went*100:.1f} cm forward, {how}{note}; backed out",
                      self.where()["xyz"])

    def set_down(self, end, what="set down", down=0.0):
        """Holding something: move the jaw tips in a straight line to end (x, y, z), keeping the
        gripper's direction, slowly; then down metres straight down; open the jaws; back out
        the same way to where it started. No contact detection: it goes exactly there."""
        q, g = self.joints()
        p = self.fk(q)[:3, 3].copy()
        k, a = self._axis(q)
        end = np.asarray(end, float)
        plan, why = self._axis_line(q, end, a, k)
        if plan is None:
            return Result(False, f"cannot {what} here: {why}", p.tolist())
        w = self._execute(np.array(plan), speed=0.015, learn_deg=2.0, settle=False)
        if w:
            how = f"stopped ({w})"
        else:
            how = f"reached the release point ({np.linalg.norm(end - p)*100:.1f} cm)"
            if down > 0:
                q1 = self.joints()[0]
                low = self.fk(q1)[:3, 3] - np.array([0.0, 0.0, down])
                plan2, why2 = self._axis_line(q1, low, a, k)
                if plan2 is None:
                    how += f"; not lowered ({why2})"
                else:
                    w2 = self._execute(np.array(plan2), speed=0.01, learn_deg=2.0, settle=False)
                    how += f", then {down*100:.2f} cm down" + (f" (stopped: {w2})" if w2 else "")
        self.set_gripper(self.s["gripper_open"])
        time.sleep(0.3)
        q2 = self.joints()[0]
        back, _ = self._axis_line(q2, p, a, k)
        if back is not None:
            self._execute(np.array(back), speed=0.02)
        return Result(True, f"{what}: {how}; jaws opened; backed out", self.where()["xyz"])

    def rub(self, spot, tilt, contact_z, stroke, strokes):
        """At the marked spot (x, y, z) and tilt: lower the jaw tips (holding the tool) to
        contact_z (m, absolute), stroke back and forth across the jaws +-stroke (m) strokes
        times, come back to the middle, and lift back to the spot's height."""
        x, y, z = spot
        r = self.move_to(x, y, z)
        if not r.ok:
            return r
        o = self.orient(tilt)
        q = self.joints()[0]
        p = self.fk(q)[:3, 3].copy()
        k, a = self._axis(q)
        ac, _ = self.jaw_axes(q)
        c = np.array([p[0], p[1], contact_z])
        down, why = self._axis_line(q, c, a, k)
        if down is None:
            return Result(False, f"cannot lower to the rubbing height here ({why})", p.tolist())
        why = self._execute(np.array(down), speed=0.015)
        if why:
            return Result(False, f"lowering stopped: {why}", self.where()["xyz"])
        done, note = 0, ""
        for i in range(strokes):
            for side in (1, -1):
                q = self.joints()[0]
                pl, w = self._axis_line(q, c + ac * stroke * side, a, k)
                if pl is None:
                    note = f" (stroke cut short: {w})"
                    break
                w = self._execute(np.array(pl), speed=0.03)
                if w:
                    note = f" (stroke stopped: {w})"
                    break
            else:
                done += 1
                continue
            break
        q = self.joints()[0]
        mid, _ = self._axis_line(q, c, a, k)
        if mid is not None:
            self._execute(np.array(mid), speed=0.03)
        q = self.joints()[0]
        up, _ = self._axis_line(q, p, a, k)
        if up is not None:
            self._execute(np.array(up), speed=0.02)
        else:
            self.move_to(p[0], p[1], p[2])
        return Result(done > 0, f"rubbed: {done} of {strokes} strokes of +-{stroke*100:.1f} cm at "
                      f"{(contact_z)*100:.1f} cm{note}" + ("" if o.ok else f" (tilt not reached: {o.reason})"),
                      self.where()["xyz"])

    def grasp(self, open_to=None, max_forward=None, watch_touch=True):
        """Go forward along the direction the gripper points until the jaws touch
        something or the jaw tips are grasp_height above the recorded surface (as when the
        demo closed), at most grasp_seek_max; close; back out the way it came; lift
        grasp_lift keeping the direction; check the object is still held. Closed jaws are
        opened first (to open_to, default gripper_open). watch_touch=False: do not stop on
        a touch, always go to where the demo closed (the servo-load stop still applies)."""
        q, g_now = self.joints()
        target = open_to if open_to is not None else self.s["gripper_open"]
        if g_now < min(target, self.s["gripper_open"]) - 5:
            self.set_gripper(target)
        q, _ = self.joints()
        p = self.fk(q)[:3, 3].copy()
        k, a = self._axis(q)
        depth, at_surface = self.grasp_depth(q)
        note = ""
        if max_forward is not None and depth > max_forward:   # the agent only grasps when close
            depth, at_surface = max_forward, True
        if depth > 0.002:
            plan, q_f = self._axis_line(q, p + a * depth, a, k)
            if plan is None:                           # as far as the arm can
                d = self._axis_max(q, p, a, k, depth)
                if d < 0.005:
                    return Result(False, "cannot move forward along the gripper here (the arm is at "
                                         "the end of its range that way); not closing", p.tolist())
                plan, q_f = self._axis_line(q, p + a * d, a, k)
                note += f" (could only go {d*100:.1f} of {depth*100:.1f} cm forward)"
            end = self.fk(plan[-1])[:3, 3]
            why = self._execute(np.array(plan), speed=0.015,
                                contact_tol=self.s["contact_tol"] if watch_touch else None,
                                learn_deg=2.0, settle=False,
                                contact_below=self._contact_zone_top(p, end))
            if why.startswith("stopped: touched"):
                note += " (touched something on the way and closed there)"
            elif why:
                return Result(False, why + " (not closing)", self.where()["xyz"])
            elif not at_surface and "could only go" not in note:
                note = f" (went the full {depth*100:.0f} cm without reaching the surface)"
        g = self.set_gripper(self.s["gripper_closed"], seconds=0.8)
        held = g > self.s["gripper_closed"] + self.s["hold_threshold"]
        if held:
            self._send(self.cmd_q, max(self.s["gripper_closed"], g - self.s["squeeze"]))
        q2 = self.joints()[0]
        p2 = self.fk(q2)[:3, 3]
        f = self.floor_z(p2[0], p2[1])
        self.grip_above_floor = max(self.s["grasp_height"], float(p2[2]) - (f if f is not None else p2[2]))
        # back out along the gripper (the way it came in), then lift keeping the direction
        back = max(self.s["back_out"], float(np.linalg.norm(p2 - p)))
        plan, _ = self._axis_line(q2, p2 - a * back, a, k)
        if plan is None:                               # as far back as it can
            d = self._axis_max(q2, p2, -a, k, back)
            plan = self._axis_line(q2, p2 - a * d, a, k)[0] if d > 0 else None
        if plan:
            self._execute(np.array(plan), speed=0.02)
        q3 = self.joints()[0]
        p3 = self.fk(q3)[:3, 3]
        plan, _ = self._axis_line(q3, p3 + np.array([0, 0, self.s["grasp_lift"]]), a, k)
        if plan is not None:
            self._execute(np.array(plan), speed=0.02)
        else:
            self.move_to(p3[0], p3[1], p3[2] + self.s["grasp_lift"])
        g_after = self.joints()[1]
        if held and g_after <= self.s["gripper_closed"] + self.s["hold_threshold"]:
            return Result(False, f"gripped it (gripper at {g:.0f}) but it slipped out while lifting "
                                 f"(gripper now {g_after:.0f})", self.where()["xyz"])
        msg = f"{'holding the object' if held else 'gripper closed on nothing'} (gripper at {g:.0f}){note}"
        return Result(held, msg, self.where()["xyz"])

    def pick(self):
        x, y, z = self.where()["xyz"]
        floor = self.floor_z(x, y)
        if floor is None:
            return Result(False, "not over the recorded (safe) area", [x, y, z])
        if z - floor > self.s["hover_height"] + 0.01:
            return Result(False, f"too high to pick ({(z - floor)*100:.0f} cm above the floor); move lower first", [x, y, z])
        # always grasp with the gripper pointing straight down
        r = self.point_down()
        if not r.ok:
            return Result(False, r.reason, r.position)
        x, y, z = self.where()["xyz"]
        # on the way down the arm tends to drift outward (away from the base); aim the
        # bottom of the descent pick_inward toward the base instead, so it ends slightly in
        r = math.hypot(x, y)
        k = max(0.0, r - self.s["pick_inward"]) / r if r > 0 else 1.0
        plan_down, why = self.plan_line([x * k, y * k, floor + self.s["grasp_height"]], pick=True)
        if plan_down is None:
            return Result(False, why, [x, y, z])
        self.set_gripper(self.s["gripper_open"])
        # go down slowly and stop if the jaw tips are held up: they have touched something
        # keep correcting sag on the way down (the posture changes), but only for small
        # errors: if the jaws are stopped by something the error grows past 2 degrees and
        # the correction stops growing, so it never pushes harder against it
        # contact only counts in the last part of the descent (below contact_zone above
        # the floor); higher up, a slow or lagging arm is not a reason to stop
        why = self._execute(plan_down, speed=0.015, contact_tol=self.s["contact_tol"],
                            learn_deg=2.0, settle=False,
                            contact_below=floor + self.s["contact_zone"])
        touched = why.startswith("stopped")
        if touched:
            now, _ = self.joints()
            above = float(self.fk(now)[2, 3]) - floor
            if above >= self.s["landed_on_object"]:
                # a jaw is resting on top of the object: closing here grabs nothing
                self.move_to(x, y, floor + 0.06, pick=True)
                return Result(False, f"stopped {above*100:.1f} cm above the floor, after going down only "
                                     f"{(z - floor - above)*100:.1f} cm ({why}); not closing. If a jaw was on "
                                     "the object, centre it between the open jaws and try again.\n"
                                     f"  debug: {getattr(self, 'last_stop_info', '')}",
                              self.where()["xyz"])
            # the jaws met the table (or the object) higher than expected, and the wrist
            # may have been pushed and tilted. Re-aim straight down, 1 cm above the point
            # of contact, starting from the last planned (untilted) posture, then close.
            now, g_now = self.joints()
            contact_z = float(self.fk(now)[2, 3])
            q_back, _ = self.ik(self.last_waypoint, np.array([x, y, contact_z + 0.01]), smooth=True)
            if q_back is not None:
                self._joint_move(q_back + self.bias, seconds=0.6, fade_bias=False)
            self.last_contact_above_floor = contact_z - floor
        self.grip_above_floor = float(self.fk(self.joints()[0])[2, 3]) - floor   # where the jaws closed
        g = self.set_gripper(self.s["gripper_closed"], seconds=0.8)
        held = g > self.s["gripper_closed"] + self.s["hold_threshold"]
        if held:
            # keep squeezing: command a little past where the jaws stopped on the object
            # (closer than LeRobot's 10-unit limit, so it is not clamped on every command)
            self._send(self.cmd_q, max(self.s["gripper_closed"], g - self.s["squeeze"]))
        up = self.move_to(x, y, floor + self.s["lift_height"], pick=True)
        msg = f"{'holding the object' if held else 'gripper closed on nothing'} (gripper at {g:.0f})"
        if touched:
            msg += (f"; touched something {self.last_contact_above_floor*100:.1f} cm above the recorded floor,"
                    " straightened and closed 1 cm above that")
        return Result(held and up.ok, msg if up.ok else f"{msg}; lift: {up.reason}", self.where()["xyz"])

    def put_down(self):
        """Lower what is held until it is resting on the table, then let go.

        The recorded floor can be 1-2 cm off from one spot to another, so the height
        alone cannot say when the object touches the table. Instead the arm aims a little
        below (0.5 cm) the expected resting height and lets go when it is held up by the
        table. A slow arm can look the same, so each time it seems held up it is tested:
        it is asked to go 2 cm lower; if it moves down, it was not resting and it goes on."""
        x, y, z = self.where()["xyz"]
        floor = self.floor_z(x, y)
        if floor is None:
            return Result(False, "not over the recorded (safe) area", [x, y, z])
        grip = max(getattr(self, "grip_above_floor", self.s["grasp_height"]), self.s["grasp_height"])
        expect = floor + grip                          # jaws here when the object sits on the floor
        aim = expect - self.s["seek_below"]            # aim a little lower, to find the table
        z_now, rested = z, False
        for attempt in range(self.s["release_tries"]):
            plan_down, why = self.plan_line([x, y, aim], pick=True)
            if plan_down is None:
                break
            why = self._execute(plan_down, speed=0.015, contact_tol=self.s["release_contact_tol"],
                                learn_deg=2.0, settle=False, contact_below=expect + self.s["rest_tol"])
            z_now = self.where()["xyz"][2]
            if not why:                                # went all the way down: nothing held it up
                break
            if why.startswith("stopped: touched"):
                z_now = self.where()["xyz"][2]
                # stopped close to the expected height: it is resting. Do not test it by
                # pushing: pushing down on the table makes the arm slide outward.
                # Stopped higher: test it, since a slow arm looks the same as resting.
                if z_now <= expect + self.s["rest_close"] or not self._still_moves_down(x, y):
                    rested = True
                    break
        z_now = self.where()["xyz"][2]
        if not rested and z_now > expect + self.s["release_tol"]:
            return Result(False, f"not letting go: the jaws are {(z_now - expect)*100:.1f} cm above where the "
                                 "object would rest on the table (it would drop). Still holding it",
                          self.where()["xyz"])
        if rested and z_now > expect + self.s["rest_tol"]:
            return Result(False, f"not letting go: held up {(z_now - expect)*100:.1f} cm above the table "
                                 "(on top of something?). Still holding it", self.where()["xyz"])
        # Before opening: command the arm to stay exactly where it is. If the command is
        # still lower than the arm (it was pressing the object onto the table), the arm
        # would jump down and sideways the moment the jaws let go, and knock the object.
        self._hold_here(0.4)
        self.last_release_xy = tuple(self.where()["xyz"][:2])   # where the object was left
        self.set_gripper(self.s["gripper_open"])
        x, y, z_now = self.where()["xyz"]            # lift straight up from where it is now
        up = self.move_to(x, y, max(z_now + 0.03, floor + 0.06), pick=True)   # always away, upward
        msg = "put down and released" + (" (felt the table)" if rested else " (did not feel the table)")
        return Result(up.ok, msg if up.ok else f"{msg}; lifting away: {up.reason}", self.where()["xyz"])

    def _still_moves_down(self, x, y):
        """Test after the arm seems held up: ask for probe_depth lower for a moment
        (more than the 1 cm it was already behind, so it is a firmer push). True if it
        moves down (it was only slow), False if it stays (it is resting on something).
        Afterwards the arm is told to stay where it is, so it does not keep pressing."""
        if self.offline:
            return False
        q0, _ = self.joints()
        z0 = float(self.fk(q0)[2, 3])
        q_low, _ = self.ik(q0, np.array([x, y, z0 - self.s["probe_depth"]]), smooth=True)
        if q_low is None:
            return False
        g = self.grip_target()
        for _ in range(int(self.s["probe_s"] * self.s["hz"])):
            self._send(q_low + self.bias, g)
            time.sleep(1 / self.s["hz"])
        q1, _ = self.joints()
        moved = z0 - float(self.fk(q1)[2, 3])
        self._send(q1 + self.bias, g)
        return moved > self.s["probe_moved"]

    def _hold_here(self, seconds):
        """Command the measured position (no sag correction, so it does not press down)
        and wait, so the servos stop pushing before the jaws open."""
        q, _ = self.joints()
        self.bias = np.zeros(5) if self.offline else self.bias * 0.0
        for _ in range(max(1, int(seconds * self.s["hz"]))):
            self._send(q, self.grip_target())
            if not self.offline:
                time.sleep(1 / self.s["hz"])

    def place(self, x, y):
        """Carry what is held to (x, y), put it down there and release it."""
        floor = self.floor_z(x, y)
        if floor is None:
            return Result(False, "the release point is outside the recorded (safe) area", self.where()["xyz"])
        r = self.move_to(x, y, floor + 0.08)
        if not r.ok:
            return r
        return self.put_down()

    def _not_following(self, want, now):
        """Why the arm is not following the command want (measured now), or ''."""
        tip = float(np.linalg.norm(self.fk(now)[:3, 3] - self.fk(want)[:3, 3]))
        dq = np.abs(np.asarray(now)[:4] - np.asarray(want)[:4])
        if tip > self.s["follow_tol"]:
            return f"jaw tips {tip*1000:.0f} mm from the command"
        if dq.max() > self.s["follow_deg"]:
            return f"{ARM[int(dq.argmax())]} {dq.max():.0f} deg from the command"
        return ""

    def _joint_move(self, q_target, seconds=3.0, fade_bias=True):
        """Smooth move of all joints to q_target (the path is not Cartesian-checked).
        Starts from where the arm is, as it is commanded now (sag correction included),
        so it does not jump; with fade_bias the correction fades out over the move (the
        target is a plain pose) and is cleared at the end. No joint goes faster than
        joint_move_dps; if the arm stops following, it stops and holds where it is.
        Returns '' or why it stopped."""
        q, _ = self.joints()
        g = self.grip_target()
        b = self.bias.copy()
        qt = np.asarray(q_target, float)
        span = float(np.max(np.abs(qt[:4] - q[:4]))) if len(qt) >= 4 else 0.0
        seconds = max(seconds, span / (self.s["joint_move_dps"] * self.speed_scale))
        n = max(1, int(seconds * self.s["hz"]))
        for k in range(1, n + 1):
            f = 0.5 - 0.5 * math.cos(math.pi * k / n)
            want = q + (qt - q) * f
            self._send(want + (b * (1 - f) if fade_bias else b), g)
            if not self.offline:
                time.sleep(1 / self.s["hz"])
                now, _ = self.joints()
                lag = self._not_following(want, now) if k > 3 else ""
                if lag:
                    self._send(now + (b * (1 - f) if fade_bias else b), g)
                    if fade_bias:
                        self.bias = b * (1 - f)
                    return f"stopped: the arm is not following ({lag})"
        if fade_bias:
            self.bias = np.zeros(5)
        if not self.offline:
            time.sleep(0.3)
        return ""

    def ready(self):
        """From the rest pose to the taught straight-down pose, the start of all work."""
        why = self._joint_move(self.ready_q)
        if why:
            return Result(False, f"{why}; holding there", self.where()["xyz"])
        return Result(True, "ready (taught straight-down pose)", self.where()["xyz"])

    def home(self):
        """Lift to a safe height, cross to above the ready spot at that height (a planned,
        checked move), close the gripper in the air, then fold to the rest pose.
        It never sweeps low across the table on the way back."""
        if abs(getattr(self, "roll_flip", 0.0)) > 0.5:  # jaws back to their usual angle first
            self.set_roll_flip(0.0)
        x, y, z = self.where()["xyz"]
        f = self.floor_z(x, y)
        safe = (f if f is not None else z) + 0.10
        if z < safe and not self.check_point([x, y, safe], pick=True):
            self.move_to(x, y, safe, pick=True)
        rx, ry, rz = self.fk(self.ready_q)[:3, 3]
        fr = self.floor_z(rx, ry)
        above_ready = [rx, ry, max(rz + 0.08, (fr if fr is not None else rz) + 0.10)]
        r = self.move_to(*above_ready)
        if not r.ok:                                   # fall back to the taught pose
            why = self._joint_move(self.ready_q)
            if why:
                return Result(False, f"not going to rest: {why}; holding there", self.where()["xyz"])
        self.set_gripper(self.s["gripper_closed"])     # close in the air, before folding
        why = self._joint_move(self.rest_q)
        if why:
            return Result(False, f"not at rest: {why}; holding there", self.where()["xyz"])
        return Result(True, "at rest", self.where()["xyz"])

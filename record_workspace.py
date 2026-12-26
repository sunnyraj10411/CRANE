#!/usr/bin/env python3
"""Record the SO-101's allowed workspace by moving the arm by hand.

The motors go limp. While RECORDING is on, every pose you move the arm through is
stored: joint angles (degrees) and, if LeRobot kinematics is available, the gripper
position (x, y, z in meters, robot base frame).

Controls (type in this terminal):
  Enter       toggle RECORDING on/off  (turn it off while moving between areas,
              so the path in between is not counted as allowed)
  q + Enter   save and quit
Ctrl+C also saves and quits.

Output (in --out, default workspace/):
  points.jsonl   every recorded pose, one per line (written as you go)
  summary.json   joint ranges, xyz bounding box, number of points
Running again appends to the same points.jsonl, so you can record in several sessions.
"""
import argparse, json, os, sys, threading, time
import numpy as np

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
PORT = "/dev/serial/by-id/YOUR-ROBOT-PORT"
URDF = "~/lerobot/examples/phone_to_so100/SO101/so101_new_calib.urdf"

ap = argparse.ArgumentParser()
ap.add_argument("--port", default=PORT)
ap.add_argument("--id", default="my_follower")
ap.add_argument("--urdf", default=URDF)
ap.add_argument("--frame", default="gripper_frame_link")
ap.add_argument("--out", default="workspace")
ap.add_argument("--hz", type=float, default=20.0)
ap.add_argument("--min-joint-deg", type=float, default=1.0, help="store a pose only after a joint moved this much")
ap.add_argument("--min-move-mm", type=float, default=5.0, help="...or the gripper moved this far")
args = ap.parse_args()

# ---------------------------------------------------------------- robot
from lerobot.robots.so_follower import SO101FollowerConfig
try:
    from lerobot.robots import make_robot_from_config
except ImportError:
    from lerobot.robots.utils import make_robot_from_config

robot = make_robot_from_config(SO101FollowerConfig(port=args.port, id=args.id, use_degrees=True))
robot.connect(calibrate=False)

kin = None
try:
    from lerobot.model.kinematics import RobotKinematics
    kin = RobotKinematics(urdf_path=os.path.expanduser(args.urdf),
                          target_frame_name=args.frame, joint_names=ARM)
except Exception as e:
    print(f"Kinematics not available ({e}); recording joint angles only.")


def read_pose():
    obs = robot.get_observation()
    q = np.array([obs[f"{j}.pos"] for j in ARM], dtype=float)
    g = float(obs["gripper.pos"])
    xyz = None
    if kin is not None:
        T = np.asarray(kin.forward_kinematics(q))
        xyz = T[:3, 3].copy()
    return q, g, xyz


# ---------------------------------------------------------------- keyboard
state = {"recording": False, "quit": False}


def keyboard():
    for line in sys.stdin:
        if line.strip().lower() == "q":
            state["quit"] = True
            return
        state["recording"] = not state["recording"]
        print(f"\n>>> RECORDING {'ON' if state['recording'] else 'OFF'}")


# ---------------------------------------------------------------- main
os.makedirs(args.out, exist_ok=True)
pts_path = os.path.join(args.out, "points.jsonl")

print("\nThe motors will go LIMP. Hold the arm before continuing.")
input("Press Enter when you are holding the arm...")
robot.bus.disable_torque()
print("Motors are limp. Press Enter to start RECORDING, Enter again to pause, q+Enter to finish.")
threading.Thread(target=keyboard, daemon=True).start()

last_q, last_xyz, n_new = None, None, 0
try:
    with open(pts_path, "a") as f:
        while not state["quit"]:
            t0 = time.time()
            q, g, xyz = read_pose()
            status = "REC " if state["recording"] else "off "
            pos = f"x={xyz[0]:+.3f} y={xyz[1]:+.3f} z={xyz[2]:+.3f}" if xyz is not None else ""
            print(f"\r[{status}] {n_new:5d} pts  {pos}  joints={np.round(q, 1)}   ", end="", flush=True)

            if state["recording"]:
                moved = last_q is None or np.max(np.abs(q - last_q)) >= args.min_joint_deg
                if xyz is not None and last_xyz is not None:
                    moved = moved or np.linalg.norm(xyz - last_xyz) * 1000 >= args.min_move_mm
                if moved:
                    rec = {"t": time.time(), "joints": dict(zip(ARM, q.round(2).tolist())),
                           "gripper": round(g, 2)}
                    if xyz is not None:
                        rec["xyz"] = xyz.round(4).tolist()
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    last_q, last_xyz, n_new = q, xyz, n_new + 1
            time.sleep(max(0.0, 1 / args.hz - (time.time() - t0)))
except KeyboardInterrupt:
    pass

# ---------------------------------------------------------------- summary (all sessions)
recs = [json.loads(l) for l in open(pts_path) if l.strip()]
summary = {"n_points": len(recs), "added_this_session": n_new}
if recs:
    Q = np.array([[r["joints"][j] for j in ARM] for r in recs])
    summary["joint_range_deg"] = {j: [float(Q[:, i].min()), float(Q[:, i].max())] for i, j in enumerate(ARM)}
    X = np.array([r["xyz"] for r in recs if "xyz" in r])
    if len(X):
        summary["xyz_min"] = X.min(0).round(4).tolist()
        summary["xyz_max"] = X.max(0).round(4).tolist()
        summary["lowest_z"] = float(X[:, 2].min().round(4))
with open(os.path.join(args.out, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print(f"\n\nSaved {n_new} new points ({len(recs)} total) to {pts_path}")
print(json.dumps(summary, indent=2))
input("\nHold the arm (motors are limp), then press Enter to disconnect...")
robot.disconnect()


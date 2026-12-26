#!/usr/bin/env python3
"""Teach the two poses the translator needs, by hand. Writes down_pose.json.

1. REST: the folded pose the arm returns to (home).
2. DOWN: the gripper pointing straight down, at any comfortable height (5-10 cm is fine).
   Only the direction is used, not the height.
"""
import json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from translator import Translator, ARM, SETTINGS

tr = Translator.__new__(Translator)          # only the robot and kinematics are needed here
tr.s = dict(SETTINGS)
tr.offline = False
tr.ranges = tr._load_ranges()                # connect() narrows these to the servos' calibrated ranges
try:                                         # the wrist roll's calibration shift, if a down_pose.json
    tr.roll_shift = float(json.load(open(SETTINGS["down_pose"])).get("roll_shift_deg", 0.0))
except (OSError, ValueError):                #   from before has one (calib_roll_shift.py); else none
    tr.roll_shift = 0.0
from lerobot.model.kinematics import RobotKinematics
tr.kin = RobotKinematics(urdf_path=os.path.expanduser(tr.s["urdf"]), target_frame_name=tr.s["frame"], joint_names=ARM)
tr.connect()

print("\nThe motors will go LIMP. Hold the arm before continuing.")
input("Press Enter when you are holding the arm...")
tr.robot.bus.disable_torque()

input("\n1) Put the arm in its REST pose (folded, as when you switch it off). Press Enter.")
rest, _ = tr.joints()

input("\n2) Hold the gripper POINTING STRAIGHT DOWN over the middle of the table, at any\n"
      "   comfortable height (5-10 cm is fine; only the direction is used),\n"
      "   jaws opening toward the left and right. Press Enter.")
down, _ = tr.joints()
T = tr.fk(down)

out = {
    "rest": dict(zip(ARM, rest.round(2).tolist())),
    "joints": dict(zip(ARM, down.round(2).tolist())),
    "R": T[:3, :3].round(5).tolist(),
    "xyz": T[:3, 3].round(4).tolist(),
    "theta": round(math.atan2(T[1, 3], T[0, 3]), 5),
}
if getattr(tr, "roll_shift", 0.0):       # keep the wrist roll's calibration shift (calib_roll_shift.py)
    out["roll_shift_deg"] = tr.roll_shift
path = SETTINGS["down_pose"]
json.dump(out, open(path, "w"), indent=2)
print(f"\nSaved {path}")
print(f"  rest joints: {np.round(rest, 1)}")
print(f"  down pose at x={T[0,3]*100:.1f} y={T[1,3]*100:.1f} z={T[2,3]*100:.1f} cm")
input("\nHold the arm (motors are limp), then press Enter to disconnect...")
tr.robot.disconnect()

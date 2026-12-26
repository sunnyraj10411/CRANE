"""Copy this folder's code to a new folder for another SO-101 (e.g. the white one), without
anything that belongs to this robot, and set the new robot's port, LeRobot id and camera.

Copied:   the scripts (*.py), notes (*.md), prompts/, vlm_config.json (the model settings).
Not copied (each robot makes its own):
          workspace/, workspace_model.json, workspace_check.png   (the recorded safe space)
          down_pose.json                                           (the taught straight-down pose)
          demos/, drop_demo.*                                      (the taught demos)
          surveys/, runs/, vlm_cache/                              (sweeps, run logs, model replies)
The old robot's serial port, robot id and camera path are replaced in every copied script.

    python3 copy_to_new_robot.py --dest ~/so101_white --port /dev/serial/by-id/usb-... \
        --robot-id white_follower [--camera /dev/v4l/by-id/usb-...]

Nothing in this folder is changed. It stops if the destination already exists.
"""
import argparse
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
COPY_DIRS = ["prompts"]
COPY_FILES_EXACT = ["vlm_config.json"]
COPY_EXT = (".py", ".md")


def old_value(text, pattern, what):
    m = re.search(pattern, text)
    if not m:
        sys.exit(f"Could not find this robot's {what} in translator.py / record_demos.py.")
    return m.group(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", required=True, help="the new folder, e.g. ~/so101_white (must not exist)")
    ap.add_argument("--port", required=True,
                    help="the new robot's serial port: see  ls /dev/serial/by-id/  (plug in only the new robot)")
    ap.add_argument("--robot-id", required=True,
                    help="a name for the new robot's LeRobot calibration, e.g. white_follower")
    ap.add_argument("--camera", help="the new robot's wrist camera: see  ls /dev/v4l/by-id/  "
                                     "(default: keep this robot's camera path)")
    a = ap.parse_args()

    dest = os.path.abspath(os.path.expanduser(a.dest))
    if os.path.exists(dest):
        sys.exit(f"{dest} already exists; choose a new folder (nothing was copied).")
    if dest == HERE or dest.startswith(HERE + os.sep):
        sys.exit("The new folder must be outside this one.")

    tr_text = open(os.path.join(HERE, "translator.py")).read()
    old_port = old_value(tr_text, r'"port":\s*"([^"]+)"', "serial port")
    old_id = old_value(tr_text, r'"robot_id":\s*"([^"]+)"', "robot id")
    old_cam = None
    if a.camera:
        old_cam = old_value(open(os.path.join(HERE, "record_demos.py")).read(),
                            r'(?m)^CAMERA\s*=\s*"([^"]+)"', "camera path")
    if a.port == old_port:
        sys.exit("That is this robot's port. Plug in only the new robot and look in /dev/serial/by-id/.")
    if a.robot_id == old_id:
        sys.exit(f"'{old_id}' is this robot's id; give the new one its own (e.g. white_follower).")

    os.makedirs(dest)
    copied, changed = [], []
    for name in sorted(os.listdir(HERE)):
        src = os.path.join(HERE, name)
        if os.path.isfile(src) and (name.endswith(COPY_EXT) or name in COPY_FILES_EXACT):
            if name == os.path.basename(__file__):
                continue
            text = open(src, encoding="utf-8").read()
            new = text
            if name.endswith(".py"):
                new = new.replace(old_port, a.port)
                new = new.replace(f'"{old_id}"', f'"{a.robot_id}"')
                if old_cam:
                    new = new.replace(old_cam, a.camera)
            with open(os.path.join(dest, name), "w", encoding="utf-8") as f:
                f.write(new)
            shutil.copymode(src, os.path.join(dest, name))
            copied.append(name)
            if new != text:
                changed.append(name)
        elif os.path.isdir(src) and name in COPY_DIRS:
            shutil.copytree(src, os.path.join(dest, name))
            copied.append(name + "/")

    print(f"Copied {len(copied)} items to {dest}:")
    print("  " + ", ".join(copied))
    print(f"Port, robot id{' and camera' if old_cam else ''} replaced in: " + (", ".join(changed) or "nothing"))
    cal = f"~/.cache/huggingface/lerobot/calibration/robots/so101_follower/{a.robot_id}.json"
    print(f"""
Next, for the new robot (run these in {dest}, with the lerobot environment active):

  cd {dest}
  source ~/lerobot-env/bin/activate

  1. Calibrate it (LeRobot's own tool; follow its prompts):
       lerobot-calibrate --robot.type=so101_follower --robot.port={a.port} --robot.id={a.robot_id}

  2. Record its safe workspace, then build the model (see WORKSPACE_SETUP.md):
       python3 record_workspace.py --out workspace
       python3 build_workspace.py
     and check workspace_check.png.

  3. Teach its straight-down and rest poses:
       python3 teach_down.py

  4. Only if its gripper cable stops the wrist turning the same way as on the first robot:
       python3 calib_roll_shift.py --file {cal}

  5. Plan and save its survey sweep (put nothing tall on the table first):
       python3 sweep.py

  6. Teach the demos it needs (each robot's camera pictures differ), e.g.:
       python3 teach_demo.py --action largepick --object bread --angle 30 --out 26 --view-cm 20 --view-tilt 39 --view-back 0 --grip-cm G
       python3 teach_demo.py --action largepick --object duster --angle 30 --out 26 --view-cm 20 --view-tilt 39 --view-back 0 --grip-cm 3.5
       python3 teach_demo.py --action drop --object plate      (the drop spot, with your usual options)
     and any others (pick, sidepick, push, place, rub) with teach_demo.py --action ...

  7. Run a job:
       python3 agent.py --task "pick the bread and put it in the plate" --keep-requests
""")


if __name__ == "__main__":
    main()

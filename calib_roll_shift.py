#!/usr/bin/env python3
"""Shift the wrist roll servo's calibration so that everything the wrist has to do fits inside
the servo's one turn: the rest pose, the usual jaw angle (and the jaw turns around it), and
"shake" turning a held object over half a turn in actions_shake.DIRECTION.

Why: the wrist roll servo measures one turn only (about -177 to +177 deg in LeRobot), and a
move cannot cross the ends of that turn. Where the ends sit depends on how the servo was
assembled. On the first robot half a turn was right; on another the cable sits the other way
and a different shift is needed. This script works the shift out from this robot's own rest
and down poses (down_pose.json) and the shake direction, choosing the one with the most room
at both ends, and shows the angles before writing anything.

What it changes (backups first, as *.bak-<time>):
  1. the wrist roll servo's Homing_Offset (its motors are switched off for that: have the arm
     folded at REST first; nothing moves), and the same value in the LeRobot calibration file;
  2. down_pose.json: "roll_shift_deg", so the translator converts readings and commands (the
     arm model and every saved pose keep their old angles; no re-teaching needed).
After a change, plan the sweep again:  python3 sweep.py --replan

    python3 calib_roll_shift.py                 # works out the shift, shows it, asks
    python3 calib_roll_shift.py --undo          # back to no shift
    python3 calib_roll_shift.py --deg 180       # a shift you choose (total, in degrees)
    python3 calib_roll_shift.py --file PATH     # the calibration file, if not found by itself
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CAL_GLOB = os.path.expanduser("~/.cache/huggingface/lerobot/calibration/robots/*/*.json")
END = 177.0          # the servo's usable range, +- (LeRobot degrees)
MARGIN = 5.0         # keep at least this much room at each end
STEPS = 4096         # servo steps per turn


def wrap180(d):
    return (float(d) + 180.0) % 360.0 - 180.0


def backup(path):
    b = f"{path}.bak-{time.strftime('%Y%m%d-%H%M%S')}"
    shutil.copy2(path, b)
    return b


def needed_span(down, direction, roll_max):
    """Model roll angles (deg, unwrapped) the wrist must be able to reach."""
    rest = float(down["rest"]["wrist_roll"])
    ready = float(down["joints"]["wrist_roll"])
    flip = ready + 180.0 * direction
    pts = {"rest pose": rest, "usual jaw angle": ready,
           f"jaws turned -{roll_max:.0f}": ready - roll_max, f"jaws turned +{roll_max:.0f}": ready + roll_max,
           "turned over (shake)": flip}
    return pts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", help="the LeRobot calibration file (default: the one found)")
    ap.add_argument("--undo", action="store_true", help="back to no shift")
    ap.add_argument("--deg", type=float, help="use this total shift (deg) instead of working it out")
    a = ap.parse_args()

    if a.file:
        cal_path = os.path.expanduser(a.file)
    else:
        found = [f for f in glob.glob(CAL_GLOB) if "follower" in f and ".bak-" not in f]
        if len(found) != 1:
            sys.exit("Could not pick the calibration file (found: "
                     f"{found or 'none'}). Give it with --file.")
        cal_path = found[0]
    down_path = os.path.join(HERE, "down_pose.json")
    cal = json.load(open(cal_path))
    down = json.load(open(down_path))
    wr = cal.get("wrist_roll")
    if not wr or "homing_offset" not in wr:
        sys.exit(f"{cal_path} has no wrist_roll homing_offset.")
    if (wr.get("range_min"), wr.get("range_max")) != (0, 4095):
        sys.exit(f"wrist_roll range is {wr.get('range_min')}..{wr.get('range_max')}, not the full "
                 "turn 0..4095 this script expects; not changing anything.")
    if "rest" not in down or "joints" not in down:
        sys.exit("down_pose.json has no rest or down pose: run teach_down.py first.")

    sys.path.insert(0, HERE)
    from translator import SETTINGS
    try:
        import actions_shake
        direction = actions_shake.DIRECTION
    except Exception:
        direction = -1
    roll_max = float(SETTINGS.get("roll_max", 45.0))
    shift_now = float(down.get("roll_shift_deg", 0.0))

    pts = needed_span(down, direction, roll_max)
    lo_m, hi_m = min(pts.values()), max(pts.values())
    if a.undo:
        target = 0.0
    elif a.deg is not None:
        target = wrap180(a.deg)
    else:
        if hi_m - lo_m > 2 * (END - MARGIN):
            sys.exit(f"the wrist would need {hi_m - lo_m:.0f} deg of turn, more than the servo's "
                     f"{2 * END:.0f}; nothing fits. Not changing anything.")
        target = wrap180(-(lo_m + hi_m) / 2)            # centre the needed span in the servo's turn
        target = round(target / (360.0 / STEPS)) * (360.0 / STEPS)
    delta = wrap180(target - shift_now)

    print(f"Calibration file: {cal_path}")
    print(f"Shake direction: {'clockwise' if direction < 0 else 'anticlockwise'} (actions_shake.DIRECTION = {direction})")
    print(f"Wrist roll shift: {shift_now:.0f} deg now -> {target:.0f} deg")
    print("Servo readings it would need (must stay inside about -177..+177):")
    ok = True
    for name, m in pts.items():
        now, new = m + shift_now, m + target
        fit = -END + MARGIN <= new <= END - MARGIN
        ok &= fit
        print(f"  {name:22s} now {now:+6.0f}   after {new:+6.0f}   {'ok' if fit else 'DOES NOT FIT'}")
    if not ok and not a.undo:
        print("Not everything fits with this shift.")
    if abs(delta) < 0.5:
        sys.exit("No change needed.")
    if input("Write this change? [y/n] ").strip().lower() not in ("y", "yes"):
        sys.exit("Nothing changed.")

    old = int(wr["homing_offset"])
    got, change_deg = write_servo(old, delta)
    if got is None:
        sys.exit("The servo was not changed; files left as they were.")
    b1, b2 = backup(cal_path), backup(down_path)
    wr["homing_offset"] = int(got)
    json.dump(cal, open(cal_path, "w"), indent=4)
    new_shift = wrap180(shift_now + change_deg)
    new_shift = round(new_shift / (360.0 / STEPS)) * (360.0 / STEPS)
    if abs(new_shift) < 0.5:
        down.pop("roll_shift_deg", None)
    else:
        down["roll_shift_deg"] = round(new_shift, 2)
    json.dump(down, open(down_path, "w"), indent=2)
    print(f"Files written (roll_shift_deg {new_shift:.1f}). Backups: {b1}\n               {b2}")
    print("Next: python3 sweep.py --replan")


def write_servo(old, delta_deg):
    """Change the wrist roll's Homing_Offset so its reading moves by delta_deg, with the motors
    off. The sign convention of the offset is measured, not assumed: the reading is checked
    before and after, and the other sign is used if it moved the wrong way.
    Returns (offset written, the reading's actual change in deg) or (None, 0)."""
    input("\nNow the servo. Have the arm FOLDED AT REST (its motors are switched off for this, it "
          "may sag onto itself). Press Enter ...")
    from translator import Translator
    tr = Translator()
    tr.connect()
    bus = tr.robot.bus
    d_steps = int(round(delta_deg * STEPS / 360.0))

    def fit(off):                                   # the servo takes -2047..2047; a whole turn is the same
        while off > 2047:
            off -= STEPS
        while off < -2047:
            off += STEPS
        return off

    try:
        bus.disable_torque()                         # all motors off (also unlocks the EEPROM)
        before = int(bus.read("Present_Position", "wrist_roll", normalize=False))
        for sign in (1, -1):
            new = fit(old + sign * d_steps)
            bus.write("Homing_Offset", "wrist_roll", int(new), normalize=False)
            time.sleep(0.3)
            got = int(bus.read("Homing_Offset", "wrist_roll", normalize=False))
            after = int(bus.read("Present_Position", "wrist_roll", normalize=False))
            moved = (after - before + STEPS // 2) % STEPS - STEPS // 2
            change = moved * 360.0 / STEPS
            print(f"  servo Homing_Offset {old} -> {got}; reading {before} -> {after} ({change:+.0f} deg)")
            if got != new:
                print("  WARNING: the servo did not take the new value.")
                bus.write("Homing_Offset", "wrist_roll", int(old), normalize=False)
                return None, 0.0
            if abs(wrap180(change - delta_deg)) < 3:
                return got, change
            print("  it moved the other way; trying the opposite sign ...")
        bus.write("Homing_Offset", "wrist_roll", int(old), normalize=False)   # put it back
        print("  could not get the wanted change; the servo is back as it was.")
        return None, 0.0
    finally:
        tr.robot.disconnect()


if __name__ == "__main__":
    main()

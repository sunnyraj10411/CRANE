#!/usr/bin/env python3
"""Turn a hand-guided recording into the robot's safety model.

The rule is simple: wherever you moved the jaw tips is safe, down to the lowest height
you went there; everywhere you did not go is unsafe. Over an obstacle (a bin, a box),
keep the arm high while recording: its floor there will be high too.

    python3 build_workspace.py                 (reads workspace/points.jsonl)
    python3 build_workspace.py --interpolate   (also fills the gaps between your strokes,
                                                with floors interpolated from around them)
    python3 build_workspace.py --interpolate --max-gap 2   (only gaps up to 2 squares wide)

With --interpolate, every unrecorded square with recorded squares on both sides of it
(within --max-gap squares, along a row, a column or a diagonal) becomes safe, its floor the
average of the recorded floors around it, closer squares counting more. Squares at the
outer edge of what you recorded stay unsafe, so the safe area does not grow outward.
Without it, only squares right next to several recorded ones are filled, with the highest
neighbouring floor (the cautious default).

Writes workspace_model.json and, if matplotlib is installed, workspace_check.png.
Every number is in meters, in the robot's own coordinates (forward kinematics).
"""
import argparse, json, math, os
import numpy as np

CELL = 0.03       # the area is divided into 3 cm squares
FILL = 1          # also allow squares next to a recorded one (closes gaps between strokes);
                  # their floor is the highest floor among their recorded neighbours
MIN_POINTS = 2    # a square needs at least this many recorded points to count
DIRS = [(1, 0), (0, 1), (1, 1), (1, -1)]   # --interpolate: row, column, both diagonals

ap = argparse.ArgumentParser()
ap.add_argument("--workspace", default="workspace")
ap.add_argument("--out", default="workspace_model.json")
ap.add_argument("--interpolate", action="store_true",
                help="fill every square between recorded ones with an interpolated floor")
ap.add_argument("--max-gap", type=int, default=3,
                help="with --interpolate: widest gap to fill, in squares (default 3 = 9 cm)")
args = ap.parse_args()

recs = [json.loads(l) for l in open(os.path.join(args.workspace, "points.jsonl")) if l.strip().startswith("{")]
W = np.array([r["xyz"] for r in recs if "xyz" in r])
if len(W) == 0:
    raise SystemExit("The recording has no xyz positions (kinematics was not available when recording).")

# lowest and highest recorded height in each square
ij = np.floor(W[:, :2] / CELL).astype(int)
cells = {}
for (i, j), z in zip(map(tuple, ij), W[:, 2]):
    c = cells.setdefault((i, j), [z, z, 0])
    c[0], c[1], c[2] = min(c[0], z), max(c[1], z), c[2] + 1
recorded = {k: v[:2] for k, v in cells.items() if v[2] >= MIN_POINTS}

# fill squares next to recorded ones (gaps between strokes), with a cautious floor
filled = dict(recorded)
for (i, j) in list(recorded):
    for di in range(-FILL, FILL + 1):
        for dj in range(-FILL, FILL + 1):
            k = (i + di, j + dj)
            if k in recorded:
                continue
            nb = [recorded[(k[0] + a, k[1] + b)] for a in (-1, 0, 1) for b in (-1, 0, 1)
                  if (k[0] + a, k[1] + b) in recorded]
            if len(nb) >= 3:                      # only fill squares surrounded on several sides
                filled[k] = [max(n[0] for n in nb), min(n[1] for n in nb)]

# --interpolate: every square between recorded ones gets an interpolated floor (this also
# replaces the cautious floor of the squares filled above, where they lie between)
interp = set()
if args.interpolate:
    g = args.max_gap

    def side(i, j, di, dj):
        for n in range(1, g + 1):
            if (i + di * n, j + dj * n) in recorded:
                return n
        return None

    imin = min(i for i, _ in recorded); imax = max(i for i, _ in recorded)
    jmin = min(j for _, j in recorded); jmax = max(j for _, j in recorded)
    for i in range(imin, imax + 1):
        for j in range(jmin, jmax + 1):
            if (i, j) in recorded:
                continue
            if not any((n1 := side(i, j, di, dj)) and (n2 := side(i, j, -di, -dj)) and n1 + n2 - 1 <= g
                       for di, dj in DIRS):
                continue
            wsum = fsum = 0.0
            tops = []
            for a in range(-g, g + 1):
                for b in range(-g, g + 1):
                    v = recorded.get((i + a, j + b))
                    if v is None:
                        continue
                    w = 1.0 / (a * a + b * b)               # closer squares count more
                    wsum += w
                    fsum += w * v[0]
                    tops.append(v[1])
            if wsum:
                filled[(i, j)] = [fsum / wsum, min(tops)]
                interp.add((i, j))

model = {
    "cell_m": CELL,
    "z_max_m": round(float(W[:, 2].max()), 3),
    "cells": {f"{i},{j}": [round(float(f), 4), round(float(c), 4)] for (i, j), (f, c) in sorted(filled.items())},
    "recorded_cells": len(recorded),
    "filled_cells": len(filled) - len(recorded),
    "interpolated_cells": len(interp),
}
with open(args.out, "w") as f:
    json.dump(model, f, indent=1)
fl = np.array([v[0] for v in filled.values()])
print(f"Safe area: {len(filled)} squares of {CELL*100:.0f} cm ({len(recorded)} recorded, {len(filled)-len(recorded)} gaps filled"
      + (f", {len(interp)} of them interpolated" if args.interpolate else "") + ")")
print(f"Floor heights: {fl.min()*100:.1f} to {fl.max()*100:.1f} cm; ceiling {model['z_max_m']*100:.1f} cm")
print(f"Saved {args.out}")

# ---------------------------------------------------------------- picture to check by eye
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("\nNo picture made: matplotlib is not installed. The model above is saved and usable.")
    print("To get the picture:  uv pip install matplotlib   (or: pip install matplotlib), then run this again.")
    raise SystemExit(0)

fig, ax = plt.subplots(figsize=(8, 6.5))
keys = np.array(list(filled.keys()))
floors = np.array([filled[tuple(k)][0] for k in keys]) * 100
edge = ["none" if tuple(k) in recorded else "orange" if tuple(k) in interp else "red" for k in keys]
sc = ax.scatter((keys[:, 1] + 0.5) * CELL * 100, (keys[:, 0] + 0.5) * CELL * 100, c=floors, cmap="viridis",
                marker="s", s=95, edgecolors=edge, linewidths=0.8)
ax.scatter(W[:, 1] * 100, W[:, 0] * 100, s=0.5, color="white", alpha=0.5)
ax.plot(0, 0, "ks", ms=8)
ax.annotate("robot base", (0, 0), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8)
ax.set_aspect("equal"); ax.invert_xaxis()
ax.set_xlabel("y, left-right (cm)"); ax.set_ylabel("x, forward (cm)")
ax.set_title("Safe squares, coloured by their floor (lowest height allowed).\n"
             "Red outline = gap filled between strokes"
             + (", orange = interpolated" if args.interpolate else "") + ". Blank = unsafe.", fontsize=10)
fig.colorbar(sc, ax=ax, shrink=0.8).set_label("floor height (cm)")
fig.tight_layout()
fig.savefig("workspace_check.png", dpi=120)
print("Saved workspace_check.png: obstacles you kept away from should show as high floors or blank.")

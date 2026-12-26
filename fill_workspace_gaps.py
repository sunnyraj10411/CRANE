"""Fill the unrecorded squares that lie BETWEEN recorded ones in workspace_model.json, with a
floor interpolated from the recorded squares around them (closer squares count more).

A square counts as "between" when recorded squares lie on both sides of it, within
--max-gap squares, along a row, a column or a diagonal. Squares at the outer edge of the
recorded area stay unrecorded (unsafe), so the safe area does not grow outward.

Run it after build_workspace.py (which writes the model afresh each time):

    python3 fill_workspace_gaps.py              # shows what it would fill, then asks
    python3 fill_workspace_gaps.py --yes        # fills without asking
    python3 fill_workspace_gaps.py --max-gap 2  # only gaps up to 2 squares (6 cm) wide

A backup is written to workspace_model.json.before_fill first. Note: an interpolated square is
one you never moved the jaws over; if something stands in a gap, re-record there instead.
"""
import argparse
import json
import math
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DIRS = [(1, 0), (0, 1), (1, 1), (1, -1)]            # row, column, both diagonals


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.join(HERE, "workspace_model.json"))
    ap.add_argument("--max-gap", type=int, default=3,
                    help="widest gap to fill, in squares (default 3 = 9 cm)")
    ap.add_argument("--yes", action="store_true", help="fill without asking")
    a = ap.parse_args()

    m = json.load(open(a.model))
    cells = m["cells"]
    c = m["cell_m"]
    rec = {tuple(map(int, k.split(","))): v for k, v in cells.items()}
    if not rec:
        sys.exit("No recorded squares in the model.")
    floors = sorted(v[0] for v in rec.values())
    table = floors[len(floors) // 10]
    imin = min(i for i, _ in rec); imax = max(i for i, _ in rec)
    jmin = min(j for _, j in rec); jmax = max(j for _, j in rec)

    def side(i, j, di, dj):
        """Distance (squares) to the nearest recorded square in this direction, or None."""
        for n in range(1, a.max_gap + 1):
            if (i + di * n, j + dj * n) in rec:
                return n
        return None

    new = {}
    for i in range(imin, imax + 1):
        for j in range(jmin, jmax + 1):
            if (i, j) in rec:
                continue
            between = False
            for di, dj in DIRS:
                n1, n2 = side(i, j, di, dj), side(i, j, -di, -dj)
                if n1 and n2 and n1 + n2 - 1 <= a.max_gap:
                    between = True
                    break
            if not between:
                continue
            wsum = fsum = 0.0                          # inverse-distance average of the recorded
            near = None                                #   squares within max_gap
            for u in range(-a.max_gap, a.max_gap + 1):
                for w in range(-a.max_gap, a.max_gap + 1):
                    v = rec.get((i + u, j + w))
                    if v is None:
                        continue
                    d = math.hypot(u, w)
                    wt = 1.0 / (d * d)
                    wsum += wt
                    fsum += wt * v[0]
                    if near is None or d < near[0]:
                        near = (d, v)
            if wsum:
                val = list(near[1])                    # same format as a recorded square
                val[0] = fsum / wsum
                new[(i, j)] = val

    if not new:
        print("No gaps between recorded squares to fill.")
        return
    print(f"{len(new)} gap squares to fill (recorded: {len(rec)}); floors above the table:")
    for (i, j), v in sorted(new.items(), key=lambda kv: (math.atan2(kv[0][1], kv[0][0]), kv[0])):
        x, y = (i + 0.5) * c, (j + 0.5) * c
        print(f"  square {i},{j}: angle {math.degrees(math.atan2(y, x)):+4.0f} deg, "
              f"{math.hypot(x, y) * 100:4.0f} cm out -> {(v[0] - table) * 100:+5.1f} cm")
    if not a.yes and input("Fill these? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Nothing changed.")
        return
    shutil.copy(a.model, a.model + ".before_fill")
    for (i, j), v in new.items():
        cells[f"{i},{j}"] = v
    json.dump(m, open(a.model, "w"))
    print(f"Filled {len(new)} squares. Backup: {os.path.basename(a.model)}.before_fill "
          f"(to undo: cp {a.model}.before_fill {a.model})")


if __name__ == "__main__":
    main()

# Recording the safe workspace

This takes about 10 minutes. You move the arm by hand while the computer records where it goes.
**That recording is the safety rule:**

- Wherever you moved the jaw tips is safe.
- In each spot, the jaw tips never go lower than the lowest point you went there.
- Everywhere you did not go is unsafe, and the robot refuses to go there.

An obstacle needs no special step: keep the arm high over it, or stay away from it.

**This covers only the jaw tips.** The rest of the arm and the wrist camera are not checked, so leave
free space around the area you record.

## Before you start

- The arm is clamped down, connected and powered.
- Obstacles are where they will stay.
- When the recorder starts, **hold the arm**. After you press Enter the motors go limp, and the arm
  drops if you are not holding it.

## Step 1: Record

    python3 record_workspace.py --out workspace

| You do | It does |
|---|---|
| press **Enter** | starts recording (`REC`) |
| press **Enter** again | pauses (`off`) |
| type **q**, then **Enter** | saves and finishes |

1. Hold the arm and press Enter. The motors go limp. Press Enter again to start recording.
2. Move the jaw tips slowly over **every area the robot may use**. Draw lines outward like the spokes
   of a fan, about 3-5 cm apart.
3. **Where the robot may pick things up**, bring the jaw tips gently down to touch the surface, often.
   The lowest point in each spot becomes the floor there.
4. Keep well above obstacles. Where the robot must never go, don't go.
5. Lift the arm high in a few places. The highest point becomes the ceiling.
6. Pause whenever you pass through a place that should not count as safe.

Running it again adds to the same recording.

## Step 2: Build and check

    python3 build_workspace.py
    python3 fill_workspace_gaps.py

Open `workspace_check.png`, which shows the area from above in 3 cm squares. Coloured squares are safe,
and the colour is the floor height. Blank squares are unsafe. Make sure nothing is coloured where the
robot must not go. If something is wrong, delete the `workspace` folder and record again.

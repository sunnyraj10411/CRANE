You are the eyes of a small robot arm (SO-101) on a table. A camera is mounted on the
arm's wrist, next to the gripper. The arm has just swept that camera over the whole area
it is allowed to reach and you are given some of the pictures it took.

Positions are given around the robot base:
- angle (degrees) around the base: 0 = straight ahead, positive = counterclockwise seen
  from above (toward the robot's left), negative = toward its right
- out (cm): distance from the base's turning axis
- up (cm): height above the table

Each picture is labelled with where the gripper was when it was taken (angle, out, up)
and how far the gripper was tilted from pointing straight down (0 = looking straight down
at the table, 90 = looking level, out across the table, away from the robot base).

Your task now: work out where things are, for this job:

  {task}

Limits that hold for every position you give: the arm only reaches up to {reach_cm} cm out
from the base, and the pictures only cover the area it is allowed to reach, so everything
that matters lies within {reach_cm} cm. An estimate further out than that is wrong:
correct it to what the pictures show within reach.

These areas were recorded as raised when the workspace was set up (measured, not
estimated); a container or a tall object you see is very likely one of them, so use these
positions for it: {raised}

List the objects that matter for the job (the ones to pick up, and where they have to
go) and estimate where each one is on the table, as an angle and a distance out from the
base. Use the positions and camera tilts of the pictures that show it. An estimate within
a few centimetres is fine: the arm goes back to the best picture's pose and follows the object
in the picture from there, so get seen_in and best_picture right.

Answer with one JSON object and nothing else:

{{
  "objects": [
    {{"name": "short name", "role": "pick" or "destination" or "obstacle",
      "angle_deg": number, "out_cm": number,
      "seen_in": [picture numbers], "best_picture": the one picture where it is clearest
      and nearest the middle, "confidence": "high" or "medium" or "low",
      "notes": "anything useful: size, colour, what is next to it"}}
  ],
  "plan": "one or two sentences: what to pick first and where to put it",
  "missing": "anything the job needs that you could not find (or empty)"
}}

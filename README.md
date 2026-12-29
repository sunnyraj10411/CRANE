# CRANE

**Training-Free Robot Manipulation with a VLM Agent, One Wrist Camera, and One Demonstration per Object**

Sunny Raj (Oakland University) and Sumit Kumar Jha (University of Florida)
[Paper on arXiv](https://arxiv.org/abs/2612.42946)

CRANE lets an off-the-shelf vision-language model (VLM) control a low-cost SO-101 robot arm. The
model looks at the wrist camera and picks one action at a time. Ordinary code works out the joint
motion, refuses anything outside the space you recorded by hand, and replays what it was shown once
for each object. Nothing is trained, and the camera is not calibrated.

This is the code used for the paper. It is research code for one arm, not a finished product.

## Safety

- **Keep a hand on the servo power plug** whenever the arm moves.
- The recorded workspace limits **only the jaw tips**. The rest of the arm and the wrist camera are
  not checked and can hit things. Leave free space around the recorded area.
- Record the workspace again when the surface height changes or there is less free space.

## What you need

- An SO-101 follower arm with a wrist camera. No leader arm is needed.
- A Linux computer with Python and [LeRobot](https://github.com/huggingface/lerobot), including its
  support for Feetech servos and for kinematics, plus `numpy`, `opencv-python` and `matplotlib`.
- The SO-101 URDF file. Set its path in `translator.py` and `record_workspace.py` (`urdf` / `URDF`).
- A VLM that accepts pictures: your own server with an OpenAI-compatible API, or a hosted one. The
  paper uses Qwen4-35B-A3B.

## Set up a robot (once per robot)

1. Set your serial port and camera. They are marked `YOUR-ROBOT-PORT` (in `translator.py` and
   `record_workspace.py`) and `YOUR-WRIST-CAMERA` (in `record_demos.py`). To find them:

       ls /dev/serial/by-id/ /dev/v4l/by-id/

2. Calibrate the arm with LeRobot, using the id in `translator.py` (`my_follower`):

       lerobot-calibrate --robot.type=so101_follower --robot.port=YOUR-ROBOT-PORT --robot.id=my_follower

3. Record the safe space by moving the arm by hand, about 10 minutes. See
   [WORKSPACE_SETUP.md](WORKSPACE_SETUP.md):

       python3 record_workspace.py --out workspace
       python3 build_workspace.py
       python3 fill_workspace_gaps.py

4. Teach the rest pose and the pointing-down pose:

       python3 teach_down.py

5. Only if the gripper cable stops the wrist from turning over: set `DIRECTION` in
   `actions_shake.py` to the side that is free, then run `python3 calib_roll_shift.py`.

6. Test the arm without a model, one test at a time: `python3 test_translator.py` followed by
   `dryrun`, `refuse`, `hover`, `repeat 25 0`, `collide`, then `pick`.

7. Plan the camera sweep, with nothing tall on the table:

       python3 sweep.py

For a second robot, `copy_to_new_robot.py` copies the code and leaves out everything that belongs to
the first one.

## Teach an object (once per object)

    python3 teach_demo.py --action pick --object cube --distance 3
    python3 teach_demo.py --action drop --object box

Follow the text on the screen, then draw a box around the object in the picture. The other actions
are `largepick`, `sidepick`, `place`, `push`, `rub`, `fold` and `opendoor`. The top of
`teach_demo.py` explains each one and gives an example command.

## Choose the model

`vlm_config.json` lists the models, and `active` picks one. `qwen4-local` expects a server on
`http://localhost:8000/v1`. Hosted models read their key from an environment variable, for example:

    export OPENROUTER_API_KEY=...

Never write a key into a file in this folder.

## Run a job

    python3 agent.py --task "Put all blocks into the box"

Each run is saved in `runs/`, with every request, reply, action and result. Add `--keep-requests` to
keep each request as a page you can open, and `--profile NAME` to use another model.

## Files

| File | What it does |
|---|---|
| `agent.py` | the main loop: survey, ask the model, check and carry out one action |
| `prompts/` | what the model is told |
| `translator.py`, `arm_geometry.py` | turn a target into joint motion, and refuse unsafe ones |
| `actions_*.py` | one file per kind of action |
| `teach_demo.py` | teach one object |
| `vlm_client.py`, `vlm_config.json` | talk to the model |
| `record_workspace.py`, `build_workspace.py`, `fill_workspace_gaps.py` | the safe space |

## Cite

    @misc{raj2026crane,
      title         = {{CRANE}: Training-Free Robot Manipulation with a {VLM} Agent, One Wrist Camera, and One Demonstration per Object},
      author        = {Raj, Sunny and Jha, Sumit Kumar},
      year          = {2026},
      eprint        = {2612.42946},
      archivePrefix = {arXiv},
      primaryClass  = {cs.RO},
      url           = {https://arxiv.org/abs/2612.42946}
    }

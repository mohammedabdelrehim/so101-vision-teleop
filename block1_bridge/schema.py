"""Block 1 command schema for two SO-101 arms (simulation only).

Routing: your LEFT hand -> arm1, your RIGHT hand -> arm2.

Topics (one set per arm, N in {1, 2}):
  /so101/armN/joint_command   sensor_msgs/JointState
      name     = JOINT_NAMES (always all 6, in this order)
      position = target joint angles in RADIANS, already clipped to JOINT_LIMITS_RAD
                 (identical to the actuator ctrlrange in SO101/so101_new_calib.xml).
                 The gripper is also in radians: CLOSED = -0.1745, OPEN = 1.7453.
      velocity/effort = empty
      header.stamp = time the command was computed
  /so101/armN/status          std_msgs/String, JSON:
      {"mode": "TRACK"|"HOLD"|"NEUTRAL", "hand_conf": float|null, "hand_age_ms": int|null}

Modes:
  TRACK   - hand seen within HAND_TIMEOUT_S; command follows the hand.
  HOLD    - hand lost (or its frame is stale); the last command is republished unchanged.
  NEUTRAL - operator pressed 'n'; the arm is driven to NEUTRAL_POSE_RAD and stays there
            until 'n' is pressed again (then HOLD -> TRACK once the hand is seen).
Commands are published at a fixed rate in every mode, so a missing topic always means
the publisher is down. The sim keeps its last command if commands stop (COMMAND_TIMEOUT_S).
"""
import json
import math

import numpy as np

ARMS = ("arm1", "arm2")
HAND_TO_ARM = {"Left": "arm1", "Right": "arm2"}

JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

# Must match <actuator ctrlrange> in SO101/so101_new_calib.xml (checked by test_bridge.py).
JOINT_LIMITS_RAD = {
    "shoulder_pan": (-1.91986, 1.91986),
    "shoulder_lift": (-1.74533, 1.74533),
    "elbow_flex": (-1.69, 1.69),
    "wrist_flex": (-1.65806, 1.65806),
    "wrist_roll": (-2.74385, 2.84121),
    "gripper": (-0.17453, 1.74533),
}
GRIPPER_CLOSED_RAD, GRIPPER_OPEN_RAD = JOINT_LIMITS_RAD["gripper"]

# Neutral = a folded, upright rest pose (checked visually in MuJoCo).
NEUTRAL_POSE_RAD = {
    "shoulder_pan": 0.0,
    "shoulder_lift": math.radians(-90),
    "elbow_flex": math.radians(90),
    "wrist_flex": math.radians(30),
    "wrist_roll": 0.0,
    "gripper": 0.0,
}

PUBLISH_HZ = 30.0
HAND_TIMEOUT_S = 0.3        # no fresh hand for this long -> HOLD
COMMAND_TIMEOUT_S = 0.5     # sim: no command for this long -> keep last ctrl, log warning
MAX_JOINT_SPEED_RAD_S = math.radians(180)   # per-joint rate limit on published commands


def topic(arm, kind):
    return f"/so101/{arm}/{kind}"


def clip_pose(pose):
    """Clip a {joint: rad} dict to JOINT_LIMITS_RAD; missing joints fall back to neutral."""
    out = {}
    for j in JOINT_NAMES:
        lo, hi = JOINT_LIMITS_RAD[j]
        v = float(pose.get(j, NEUTRAL_POSE_RAD[j]))
        out[j] = min(hi, max(lo, v)) if math.isfinite(v) else NEUTRAL_POSE_RAD[j]
    return out


def rate_limit(prev, target, dt, max_speed=MAX_JOINT_SPEED_RAD_S):
    step = max_speed * max(dt, 0.0)
    return {j: prev[j] + float(np.clip(target[j] - prev[j], -step, step)) for j in JOINT_NAMES}


def status_json(mode, hand_conf=None, hand_age_s=None):
    return json.dumps({
        "mode": mode,
        "hand_conf": None if hand_conf is None else round(float(hand_conf), 3),
        "hand_age_ms": None if hand_age_s is None else int(hand_age_s * 1000),
    })

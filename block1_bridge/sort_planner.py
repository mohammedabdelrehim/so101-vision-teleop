"""Scripted 'virtual hand' for the sort task.

Plans top-down grasps in gripper space, converts every waypoint into an ArmIntent (the same
6 controls a tracked hand produces), and plays the waypoints back by interpolating
intents over time. If this succeeds, the task is doable through the hand's control space.
"""
import math

import mujoco
import numpy as np

from dual_scene import ARM_BASE_Y, ARM_XML, PAD_Z
from hand_mapping import CONTROL_POINT, ArmIntent, ArmMapper, PlanarIK
from schema import JOINT_LIMITS_RAD, NEUTRAL_POSE_RAD
from sort_task import BIN_XY, CUBE_HALF, CUBE_XY

GRASP_POINT = CONTROL_POINT  # cube centre, gripper-body frame (see hand_mapping.CONTROL_POINT)
Z_GRASP = 0.026      # grasp point height when gripping a cube (pads reach ~2 cm below it)
Z_ABOVE = 0.10       # travel height
Z_DROP = 0.085       # release height over a bin
SOLVE_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


class TopDownSolver:
    """Joint solution with the grasp point at p (arm frame), fingers pointing straight down
    and the jaw closing axis square to the world x/y axes (cube faces)."""

    def __init__(self, arm_xml=ARM_XML):
        self.m = mujoco.MjModel.from_xml_path(str(arm_xml))
        self.d = mujoco.MjData(self.m)
        self.adr = [self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in SOLVE_JOINTS]
        self.gripper = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        self.lo = np.array([JOINT_LIMITS_RAD[j][0] for j in SOLVE_JOINTS])
        self.hi = np.array([JOINT_LIMITS_RAD[j][1] for j in SOLVE_JOINTS])

    def residual(self, q, p):
        self.d.qpos[:] = 0
        self.d.qpos[self.adr] = q
        mujoco.mj_kinematics(self.m, self.d)
        R = self.d.xmat[self.gripper].reshape(3, 3)
        pos = self.d.xpos[self.gripper] + R @ GRASP_POINT
        approach = -R[:, 2]           # fingers point along gripper -z
        closing = R[:, 0]             # jaws close along gripper x
        return np.concatenate([(pos - p) * 10.0,
                               (approach - [0, 0, -1]) * 1.0,
                               [closing[0] * closing[1] * 2.0]])

    def solve(self, p, q0=None):
        q = np.array(q0 if q0 is not None else [math.atan2(p[1], p[0] - 0.04), -0.3, 0.8, 1.3, 0.0], float)
        for _ in range(200):
            r = self.residual(q, p)
            J = np.zeros((len(r), 5))
            for k in range(5):
                dq = np.zeros(5)
                dq[k] = 1e-5
                J[:, k] = (self.residual(q + dq, p) - r) / 1e-5
            step = -J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(len(r)), r)
            q = np.clip(q + np.clip(step, -0.2, 0.2), self.lo, self.hi)
            if np.linalg.norm(step) < 1e-7:
                break
        r = self.residual(q, p)
        return q, float(np.linalg.norm(r[:3]) / 10.0), float(np.linalg.norm(r[3:6]))


def joints_to_intent(mapper: ArmMapper, q, grip):
    pan, lift, elbow, wf, roll = q
    n = NEUTRAL_POSE_RAD
    off = mapper.ik.tip_xz(lift, elbow, wf) - mapper.neutral_tip_xz
    return ArmIntent(pan=pan - n["shoulder_pan"], reach=float(off[0]), height=float(off[1]),
                     pitch=wf - (n["wrist_flex"] - (lift - n["shoulder_lift"]) - (elbow - n["elbow_flex"])),
                     roll=roll - n["wrist_roll"], grip=grip)


def lerp_intent(a: ArmIntent, b: ArmIntent, s):
    s = min(max(s, 0.0), 1.0)
    s = s * s * (3 - 2 * s)  # smoothstep, like an unhurried hand
    return ArmIntent(*[(1 - s) * getattr(a, f) + s * getattr(b, f)
                       for f in ("pan", "reach", "height", "pitch", "roll", "grip")])


def plan_arm(mapper: ArmMapper, solver: TopDownSolver, order=("red", "blue")):
    """[(duration_s, ArmIntent)] for one arm sorting its own cubes (arm-local coordinates)."""
    OPEN, CLOSED = 0.75, 0.0
    steps = [(1.0, ArmIntent(grip=OPEN))]
    q = None
    worst = 0.0
    for color in order:
        cx, cy = CUBE_XY[color]
        bx, by = BIN_XY[color]
        for (x, y, z, g, t) in ((cx, cy, Z_ABOVE, OPEN, 1.6), (cx, cy, Z_GRASP, OPEN, 1.0),
                                (cx, cy, Z_GRASP, CLOSED, 1.2), (cx, cy, Z_ABOVE, CLOSED, 1.0),
                                (bx, by, Z_ABOVE, CLOSED, 1.6), (bx, by, Z_DROP, CLOSED, 0.6),
                                (bx, by, Z_DROP, OPEN, 0.6), (bx, by, Z_ABOVE, OPEN, 0.6)):
            q, pos_err, ang_err = solver.solve(np.array([x, y, z]), q)
            worst = max(worst, pos_err)
            steps.append((t, joints_to_intent(mapper, q, g)))
    steps.append((1.8, ArmIntent(grip=0.3)))
    return steps, worst


class IntentPlayer:
    def __init__(self, steps):
        self.steps, self.i, self.t, self.prev = steps, 0, 0.0, ArmIntent(grip=steps[0][1].grip)

    def done(self):
        return self.i >= len(self.steps)

    def step(self, dt):
        if self.done():
            return self.steps[-1][1]
        dur, target = self.steps[self.i]
        self.t += dt
        it = lerp_intent(self.prev, target, self.t / dur)
        if self.t >= dur:
            self.prev, self.t, self.i = target, 0.0, self.i + 1
        return it


def arm_local_mirror(arm):
    """Both arms use the same local layout; nothing to mirror (kept for clarity)."""
    return ARM_BASE_Y()[arm]

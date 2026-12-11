"""Offline checks for the Block 1 bridge (no camera, no ROS, no robot).
Run: python block1_bridge/test_bridge.py"""
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dual_scene import ARM_XML, actuator_ids, build_model  # noqa: E402
from hand_mapping import ArmMapper, HandFeatures, PlanarIK  # noqa: E402
from schema import JOINT_LIMITS_RAD, JOINT_NAMES, NEUTRAL_POSE_RAD, clip_pose, rate_limit  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


# 1. schema limits == XML actuator ctrlrange
m1 = mujoco.MjModel.from_xml_path(str(ARM_XML))
for j in JOINT_NAMES:
    cr = m1.actuator_ctrlrange[mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_ACTUATOR, j)]
    check(f"limit {j}", np.allclose(cr, JOINT_LIMITS_RAD[j], atol=1e-4), f"xml={cr.round(5)}")

# 2. dual scene: 12 actuators, both arms resolvable
dm = build_model()
check("dual scene actuators", dm.nu == 12, f"nu={dm.nu}")
check("arm ids resolve", len(actuator_ids(dm, "arm1", JOINT_NAMES) + actuator_ids(dm, "arm2", JOINT_NAMES)) == 12)

# 3. clip/rate-limit
c = clip_pose({"shoulder_pan": 9.0, "gripper": float("nan")})
check("clip high", c["shoulder_pan"] == JOINT_LIMITS_RAD["shoulder_pan"][1])
check("nan -> neutral", c["gripper"] == NEUTRAL_POSE_RAD["gripper"])
r = rate_limit(NEUTRAL_POSE_RAD, {**NEUTRAL_POSE_RAD, "shoulder_pan": 1.0}, 0.1)
check("rate limit", abs(r["shoulder_pan"] - math.radians(18)) < 1e-9, f"{math.degrees(r['shoulder_pan']):.1f}deg/0.1s")

# 4. mapping directions, using FK on the real model
ik = PlanarIK()
site = mujoco.mj_name2id(ik.m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")


def fk(pose):
    ik.d.qpos[:] = 0
    for j in JOINT_NAMES:
        ik.d.qpos[ik.q_adr[j]] = pose[j]
    mujoco.mj_kinematics(ik.m, ik.d)
    R = ik.d.site_xmat[site].reshape(3, 3)
    wrist = ik.d.xpos[ik.wrist].copy()
    return ik.d.site_xpos[site].copy(), R, wrist


def run(hand, steps=40):
    mp = ArmMapper(ik)
    base = HandFeatures(0.3, 0.5, 0.12, 0.0, 60.0, 0.9)
    mp.update(base, 1 / 30)
    for _ in range(steps):
        pose, off = mp.update(hand, 1 / 30)
    return pose, off


p0, R0, w0 = fk(clip_pose(NEUTRAL_POSE_RAD))
pose, _ = run(HandFeatures(0.3, 0.5, 0.12, 0.0, 60.0, 0.9))
check("still hand -> neutral", all(abs(pose[j] - clip_pose(NEUTRAL_POSE_RAD)[j]) < 1e-3 for j in JOINT_NAMES[:5]))

pose, off = run(HandFeatures(0.3, 0.30, 0.12, 0.0, 60.0, 0.9))   # hand up 0.2 image
p, R, w = fk(pose)
check("hand up -> wrist up", w[2] - w0[2] > 0.05, f"dz={w[2] - w0[2]:+.3f}m target={off[1]:+.3f}")
check("IK accuracy (up)", abs((w[2] - w0[2]) - off[1]) < 0.005 and abs(w[0] - w0[0]) < 0.005)
pitch_err = math.degrees(math.acos(np.clip(np.dot(R[:, 2], R0[:, 2]), -1, 1)))
check("gripper pitch held (up)", pitch_err < 2.0, f"err={pitch_err:.2f}deg")

pose, off = run(HandFeatures(0.3, 0.5, 0.16, 0.0, 60.0, 0.9))    # hand 1.33x bigger
p, R, w = fk(pose)
check("hand nearer -> reach forward", w[0] - w0[0] > 0.04, f"dx={w[0] - w0[0]:+.3f}m target={off[0]:+.3f}")
pitch_err = math.degrees(math.acos(np.clip(np.dot(R[:, 2], R0[:, 2]), -1, 1)))
check("gripper pitch held (reach)", pitch_err < 2.0, f"err={pitch_err:.2f}deg")

pose, _ = run(HandFeatures(0.45, 0.5, 0.12, 0.0, 60.0, 0.9))     # hand to operator's right
p, _, _ = fk(pose)
check("hand right -> gripper to arm's right (-y)", p[1] - p0[1] < -0.03, f"dy={p[1] - p0[1]:+.3f}m")

pose, _ = run(HandFeatures(0.3, 0.5, 0.12, 0.0, 10.0, 0.9))
check("pinch -> gripper closed", pose["gripper"] <= JOINT_LIMITS_RAD["gripper"][0] + 1e-3)
pose, _ = run(HandFeatures(0.3, 0.5, 0.12, 0.0, 120.0, 0.9))
check("open -> gripper open", pose["gripper"] >= JOINT_LIMITS_RAD["gripper"][1] - 1e-3)

pose, _ = run(HandFeatures(0.3, -2.0, 5.0, 3.0, 60.0, 0.9))       # absurd input stays in bounds
check("absurd input within limits", all(JOINT_LIMITS_RAD[j][0] <= pose[j] <= JOINT_LIMITS_RAD[j][1] for j in JOINT_NAMES))

# 5. intent round trip + pitch (6th control) + swapped sides
from hand_mapping import ArmIntent, ArmMapper as _AM  # noqa: E402
from sort_planner import joints_to_intent  # noqa: E402
from dual_scene import ARM_BASE_Y  # noqa: E402
mp5 = _AM(ik)
pose_a, _ = mp5.intent_to_pose(ArmIntent(pan=0.3, reach=0.08, height=0.05, pitch=0.6, roll=-0.4, grip=0.2))
it = joints_to_intent(mp5, [pose_a[j] for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")], 0.2)
pose_b, _ = _AM(ik).intent_to_pose(it)
check("intent round trip", all(abs(pose_a[j] - pose_b[j]) < 1e-3 for j in JOINT_NAMES))
check("sides swapped: arm1 on screen right (-y)", ARM_BASE_Y()["arm1"] < 0 < ARM_BASE_Y()["arm2"])

# 6. reach signal must not collapse when the hand tilts/rolls (it pulled the arm back before)
from hand_mapping import REACH_GAIN_M, palm_scale  # noqa: E402
_palm = np.zeros((21, 3))
_palm[[0, 5, 9, 13, 17]] = [[0, 0, 0], [0.035, -0.085, 0], [0.012, -0.09, 0], [-0.01, -0.085, 0], [-0.03, -0.075, 0]]


def _rot(ax, a):
    c, s_ = math.cos(a), math.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]]),
            "z": np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])}[ax]


def _reach(R, Z, s0=None, f_assumed=600.0):
    P = _palm @ R.T                                    # true camera focal length: 600 px
    img = P[:, :2] * 600.0 / (Z + P[:, 2:3])
    sc = palm_scale(img, P, f_assumed)
    return sc if s0 is None else REACH_GAIN_M * (sc / s0 - 1)


for f_as in (600.0, 480.0, 720.0):                     # exact and +-20 % wrong field of view
    _s0 = _reach(np.eye(3), 0.5, f_assumed=f_as)
    worst = max(abs(_reach(_rot("x", math.radians(t)) @ _rot("z", math.radians(r)), 0.5, _s0, f_as))
                for t in (0, 30, 45, 60, 70) for r in (-40, 0, 40))
    check(f"reach drift < 2 cm when hand tilts 0-70deg / rolls +-40deg (f {f_as:.0f}px)", worst < 0.02,
          f"worst drift {worst * 100:.1f} cm")
_s0 = _reach(np.eye(3), 0.5)
r15 = _reach(_rot("x", math.radians(60)), 0.35, _s0)
check("hand 15 cm closer while tilted 60deg -> reach >= 11 cm", r15 >= 0.11, f"reach {r15 * 100:.1f} cm")

# 7. tip-space control, re-centring, jitter
from hand_mapping import CONTROL_POINT  # noqa: E402
_g = mujoco.mj_name2id(ik.m, mujoco.mjtObj.mjOBJ_BODY, "gripper")


def tip3(pose):
    fk(pose)
    return ik.d.xpos[_g] + ik.d.xmat[_g].reshape(3, 3) @ CONTROL_POINT


_m7 = ArmMapper(ik)
t_a = tip3(_m7.intent_to_pose(ArmIntent(reach=0.02, height=-0.03, pitch=0.0))[0])
t_b = tip3(_m7.intent_to_pose(ArmIntent(reach=0.02, height=-0.03, pitch=math.radians(60)))[0])
check("pitch pivots about the gripper tip", np.linalg.norm(t_a - t_b) < 0.003, f"tip moved {1000 * np.linalg.norm(t_a - t_b):.1f} mm")
t0_ = tip3(_m7.intent_to_pose(ArmIntent())[0])
_p_dn = _m7.intent_to_pose(ArmIntent(height=-0.08, pitch=math.radians(60)))[0]
t_dn = tip3(_p_dn)
low_dn = _m7.floor.lowest(_p_dn)
# the finger pads reach ~2 cm below the grasp point: the grasp point gets down to cube-grasp height
# (sort demo: 2.6 cm) while the gripper's lowest point stays just above the table
check("lowered fully: grasp point at cube-grasp height", t_dn[2] < 0.03, f"tip z={t_dn[2]:.3f} (from {t0_[2]:.3f})")
check("lowered fully: gripper stops 2-10 mm above the table", 0.002 <= low_dn < 0.010, f"lowest point {1000 * low_dn:.1f} mm")

_m8 = ArmMapper(ik)
for k in range(30):
    _m8.update(HandFeatures(0.3, 0.5 + 0.004 * k, 0.12, 0.0, 60.0, 0.9), 1 / 30)  # hand moves down ~4.6 cm
before = _m8.intent_to_pose(_m8.last)[0]
_m8.reindex()
after = _m8.update(HandFeatures(0.3, 0.2, 0.12, 0.0, 60.0, 0.9), 1 / 30)[0]       # comes back much higher
check("re-centre: arm stays when hand returns elsewhere",
      all(abs(before[j] - after[j]) < 1e-3 for j in JOINT_NAMES if j != "gripper"))
for k in range(30):
    after = _m8.update(HandFeatures(0.3, 0.2 + 0.01 * k, 0.12, 0.0, 60.0, 0.9), 1 / 30)[0]
check("re-centre: moving down again continues downward", tip3(after)[2] < tip3(before)[2] - 0.015,
      f"{tip3(before)[2]:.3f} -> {tip3(after)[2]:.3f}")

rng = np.random.default_rng(0)
_m9 = ArmMapper(ik)
tips, offs = [], []
for k in range(300):   # hand held still, MediaPipe-like noise: 2 px, 3 % scale, 3 deg pitch/roll, 3 deg grip
    h = HandFeatures(0.3 + rng.normal(0, 0.003), 0.5 + rng.normal(0, 0.004), 0.12 * (1 + rng.normal(0, 0.03)),
                     rng.normal(0, 0.05), 60 + rng.normal(0, 3), 0.9, pitch=rng.normal(0, 0.05))
    pose, off = _m9.update(h, 1 / 30)
    if k > 60:
        tips.append(tip3(pose))
        offs.append(off)
jit = float(np.max(np.std(np.array(tips), axis=0)))
cmd_jit = float(np.max(np.std(np.array(offs), axis=0)))
# (before, the tip sat pinned against the shoulder limit here, which hid the input noise)
check("still hand: filtered command jitter < 3 mm", cmd_jit < 0.003, f"std={1000 * cmd_jit:.2f} mm")
check("still hand: IK adds no jitter of its own", jit < cmd_jit + 0.0003, f"tip std={1000 * jit:.2f} mm")
_m10 = ArmMapper(ik)
_m10.update(HandFeatures(0.3, 0.5, 0.12, 0.0, 60.0, 0.9), 1 / 30)
for k in range(9):   # fast move: 0.3 s, hand drops 0.15 of image height
    _, off = _m10.update(HandFeatures(0.3, 0.5 + 0.15 * (k + 1) / 9, 0.12, 0.0, 60.0, 0.9), 1 / 30)
check("fast move: < 25 % lag at the end of a 0.3 s move", off[1] < -0.75 * 0.15 * 0.40, f"height {off[1]:+.3f} of {-0.15 * 0.40:+.3f}")

print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)

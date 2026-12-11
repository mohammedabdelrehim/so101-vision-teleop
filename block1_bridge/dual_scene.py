"""Build one MuJoCo model with two SO-101 arms from SO101/so101_new_calib.xml.

Both arms face +x and the default view is from behind them. Sides are SWAPPED (user choice):
arm1 (your LEFT hand) sits at y=-ARM_SPACING/2 = the screen's RIGHT,
arm2 (your RIGHT hand) sits at y=+ARM_SPACING/2 = the screen's LEFT.
Every name in the arm gets a prefix: "arm1/shoulder_pan", "arm2/gripper", ...
"""
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent
ARM_XML = REPO / "SO101" / "so101_new_calib.xml"
ARM_SPACING = 0.40  # metres between the two bases


def ARM_BASE_Y(spacing=ARM_SPACING):
    return {"arm1": -spacing / 2, "arm2": spacing / 2}


# Finger pads (gripper body frame, from the mesh vertices): the fixed finger's inner face is
# at x=-0.0079 and the moving finger's (at gripper=0) at x=+0.0079, both spanning z in
# [-0.104, -0.062]. The convex hulls of the jaw meshes fill the gap between the fingers, so
# those two hulls stop colliding and these boxes do the grasping instead.
PAD_HALF = np.array([0.006, 0.008, 0.020])
PAD_Z = -0.083
FIXED_PAD_POS = np.array([-0.0079 - PAD_HALF[0], 0.0, PAD_Z])
MOVING_PAD_POS_GRIPPER = np.array([0.0079 + PAD_HALF[0], 0.0, PAD_Z])
# The XML lets the gripper squeeze with 3.35 N*m (~43 N at the fingertips); a soft-contact
# cube then pops out. 1.5 N*m (~19 N) holds 20 g cubes and still closes in ~0.6 s
# against the joint damping (0.6 N*m is too slow: ~57 deg/s).
GRIPPER_FORCE_NM = 1.5
JAW_HULLS = ("wrist_roll_follower_so101_v1", "moving_jaw_so101_v1")


def _add_finger_pads(arm_spec):
    for g in arm_spec.geoms:
        if g.meshname in JAW_HULLS and g.contype:
            g.contype, g.conaffinity = 0, 0
    pad = dict(type=mujoco.mjtGeom.mjGEOM_BOX, size=PAD_HALF.tolist(), rgba=[0.2, 0.2, 0.2, 1],
               friction=[1.5, 0.05, 0.001], condim=4, contype=1, conaffinity=1, group=3,
               solref=[0.004, 1.0], solimp=[0.95, 0.99, 0.001, 0.5, 2])
    arm_spec.body("gripper").add_geom(name="fixed_pad", pos=FIXED_PAD_POS.tolist(), **pad)
    jaw = arm_spec.body("moving_jaw_so101_v1")
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.array(jaw.quat, dtype=float))
    R = R.reshape(3, 3)
    jaw.add_geom(name="moving_pad", pos=(R.T @ (MOVING_PAD_POS_GRIPPER - np.array(jaw.pos))).tolist(), **pad)
    arm_spec.actuator("gripper").forcerange = [-GRIPPER_FORCE_NM, GRIPPER_FORCE_NM]


def build_spec(arm_xml=ARM_XML, spacing=ARM_SPACING, task=None):
    arm_xml = Path(arm_xml).resolve()
    parent = mujoco.MjSpec()
    parent.modelname = "so101_dual"
    parent.compiler.degree = False
    parent.option.timestep = 0.002
    parent.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC   # better grasp friction
    parent.option.impratio = 10

    parent.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    parent.visual.headlight.ambient = [0.3, 0.3, 0.3]
    parent.visual.global_.azimuth = 180
    parent.visual.global_.elevation = -25
    parent.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                       builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, mark=mujoco.mjtMark.mjMARK_EDGE,
                       rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3], markrgb=[0.8, 0.8, 0.8],
                       width=300, height=300)
    parent.add_material(name="grid", textures=["", "grid"], texuniform=True, texrepeat=[5, 5],
                        reflectance=0.2)
    wb = parent.worldbody
    wb.add_light(pos=[0, 0, 3.0], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.05], material="grid",
                friction=[1.0, 0.005, 0.0001])

    for arm, y in ARM_BASE_Y(spacing).items():
        child = mujoco.MjSpec.from_file(str(arm_xml))
        child.meshdir = str(arm_xml.parent / "assets")
        _add_finger_pads(child)
        frame = wb.add_frame(pos=[0.0, y, 0.0])
        parent.attach(child, prefix=f"{arm}/", frame=frame)

    if task == "sort":
        from sort_task import add_sort_task
        add_sort_task(parent, ARM_BASE_Y(spacing))
    return parent


def build_model(arm_xml=ARM_XML, spacing=ARM_SPACING, task=None):
    return build_spec(arm_xml, spacing, task).compile()


def actuator_ids(model, arm, joint_names):
    """Actuator index for each joint of one arm, in joint_names order."""
    ids = []
    for j in joint_names:
        i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{arm}/{j}")
        if i < 0:
            raise KeyError(f"actuator {arm}/{j} not found")
        ids.append(i)
    return ids


if __name__ == "__main__":
    m = build_model()
    print(f"bodies={m.nbody} joints={m.njnt} actuators={m.nu}")
    for i in range(m.nu):
        print(f"  {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i):22s} ctrlrange={m.actuator_ctrlrange[i]}")

"""Hand features -> SO-101 joint targets (radians), one instance per arm.

Block 1 uses a single camera (2D). Control is RELATIVE, like upstream follow.py: the
first time a hand is seen (or when 'c' is pressed) its pose is latched as the origin and
the arm is at NEUTRAL_POSE_RAD. After that:
  hand left/right in image   -> shoulder_pan
  hand up/down in image      -> gripper TIP height (IK on shoulder_lift + elbow_flex)
  hand nearer/farther        -> gripper TIP reach  (palm scale, tilt-invariant; IK as above)
  hand pitch (fingers tilt)  -> gripper pitch, pivoting about the tip (wrist_flex)
  hand roll in image plane   -> wrist_roll
  thumb-wrist-middle angle   -> gripper        (upstream mapping: 15..90 deg = closed..open)

Two stages, so anything can drive the arm through exactly the hand's control space:
  HandFeatures --(ArmMapper.features_to_intent)--> ArmIntent --(intent_to_pose)--> joints
ArmIntent = 6 independent controls: pan, reach, height, pitch, roll, grip. (reach, height)
place the gripper's CONTROL_POINT (between the fingers, where a cube sits) relative to where
it is in the neutral pose; pitch tilts the gripper about that point, so pointing down does
not drag the tip away (with wrist control, 60 deg of pitch swung the tip 12 cm back).
shoulder_lift + elbow_flex (IK) place the wrist; wrist_flex holds the absolute pitch.

Re-centring ("indexing", like lifting a mouse): when a hand comes back after being lost,
the arm stays where it is and the hand's new position becomes the reference. Move your hand
out of view, bring it back higher up, keep going down. 'c' in the node resets to neutral.
Stereo later replaces only `HandFeatures -> ArmIntent`.
"""
import math
from dataclasses import dataclass

import sys
from pathlib import Path

import mujoco
import numpy as np

from dual_scene import ARM_XML, PAD_Z

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "SO101_Human_Teleop"))
from lib.utils.one_euro_filter import OneEuroFilter  # noqa: E402  (upstream's filter)
from schema import GRIPPER_CLOSED_RAD, GRIPPER_OPEN_RAD, JOINT_LIMITS_RAD, JOINT_NAMES, NEUTRAL_POSE_RAD, clip_pose

# --- Tuning (all bounds are relative to the latched origin) ---------------------------
PAN_GAIN_RAD_PER_IMG = math.radians(150)   # hand moves 0.2 of image width -> 30 deg pan
PAN_MAX_RAD = math.radians(75)
HEIGHT_GAIN_M_PER_IMG = 0.40               # hand moves 0.25 of image height -> 10 cm
REACH_GAIN_M = 0.30                        # hand ~15 cm closer (50->35 cm, scale x1.43) -> +13 cm reach
# (reach, height) bounds of the gripper tip relative to its neutral spot (x=0.22 m, z=0.084 m):
# height -0.08 puts the tip 4 mm above the table.
OFFSET_MIN_M = np.array([-0.10, -0.08])
OFFSET_MAX_M = np.array([0.12, 0.14])
# Point the arm positions: between the finger pads, against the fixed finger (gripper-body
# frame). The fixed finger's inner face is at x=-0.0079; a 2.4 cm cube's centre sits 1.5 cm in.
CONTROL_POINT = np.array([-0.0079 + 0.012 + 0.003, 0.0, PAD_Z])
PITCH_GAIN = 1.0
PITCH_DIRECTION = 1.0                      # flip if wrist_flex tilts opposite to your hand
PITCH_MIN_RAD, PITCH_MAX_RAD = math.radians(-40), math.radians(100)
ROLL_GAIN = 1.0
ROLL_DIRECTION = -1.0                      # flip if wrist_roll turns opposite to your hand
GRIP_CLOSED_DEG, GRIP_OPEN_DEG = 15.0, 90.0
# One-Euro filter per feature: (min_cutoff Hz, beta). Low min_cutoff = calm when still,
# beta = how quickly it loosens up when you move fast. Depth (reach) is the noisiest.
FILTER = {"x": (1.0, 3.0), "y": (1.0, 3.0), "log_size": (0.4, 1.5), "roll": (0.8, 0.6),
          "grip": (1.5, 0.02), "pitch": (0.5, 0.6)}


@dataclass
class HandFeatures:
    """2D features of one hand in a NON-mirrored-by-the-math sense: x, y normalized image
    coords of the wrist in the displayed (mirrored) frame, so +x = operator's right."""
    x: float
    y: float
    size: float        # palm scale in the image (palm_scale / image height); grows as the hand nears
    roll: float        # angle (rad) of index_mcp -> pinky_mcp in the image
    grip_deg: float    # thumb_tip - wrist - middle_tip angle
    conf: float
    pitch: float = 0.0  # fingers tilting toward(+)/away from the camera, rad (MediaPipe world landmarks)


@dataclass
class ArmIntent:
    """The 6 things a hand commands, relative to the neutral pose."""
    pan: float = 0.0      # rad, + = toward the arm's left (+y)
    reach: float = 0.0    # m, wrist forward from neutral (in the arm's vertical plane)
    height: float = 0.0   # m, wrist up from neutral
    pitch: float = 0.0    # rad added to wrist_flex on top of pitch-hold
    roll: float = 0.0     # rad added to wrist_roll
    grip: float = 0.5     # 0 = closed .. 1 = open


PALM = (0, 5, 9, 13, 17)  # wrist + the four finger knuckles (MCP joints)


def palm_scale(img_px, world_m, f_px):
    """Inverse depth of the WRIST, as f/Z_wrist (pixels per metre at the wrist), independent of
    how the hand is tilted or rolled.

    img_px: (21, 2) landmark pixels; world_m: (21, 3) MediaPipe world landmarks (metres,
    camera-aligned axes, smaller z = nearer the camera); f_px: focal length in pixels.
    Each palm segment's image length is f/Z_seg times its world length projected on the image
    plane, which gives that segment's depth Z_seg. Its midpoint sits (z_mid - z_wrist) nearer
    or farther than the wrist, so Z_wrist = Z_seg - (z_mid - z_wrist); the segments are
    combined weighted by projected length. (The old wrist->middle-knuckle length halved at
    60 deg of tilt and pulled the arm back exactly when pointing down to grasp; the plain
    palm average still drifted ~5 cm because tilting brings the knuckles nearer.)"""
    zw = world_m[0][2]
    num = den = 0.0
    for a_i, a in enumerate(PALM):
        for b in PALM[a_i + 1:]:
            li = float(np.linalg.norm(img_px[b] - img_px[a]))
            lw = float(np.linalg.norm(world_m[b][:2] - world_m[a][:2]))
            if lw < 0.01 or li < 1.0:
                continue  # segment seen nearly end-on: no information
            z_wrist = f_px * lw / li - (0.5 * (world_m[a][2] + world_m[b][2]) - zw)
            num += lw * lw * z_wrist
            den += lw * lw
    if den <= 0.0:
        return float("nan")
    z = num / den
    return f_px / z if z > 0.05 else float("nan")


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class PlanarIK:
    """Damped-least-squares IK for the `wrist` body position in the arm's vertical plane,
    moving only shoulder_lift and elbow_flex, on the real so101_new_calib.xml model."""

    def __init__(self, arm_xml=ARM_XML):
        self.m = mujoco.MjModel.from_xml_path(str(arm_xml))
        self.d = mujoco.MjData(self.m)
        self.q_adr = {j: self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in JOINT_NAMES}
        self.dof = [self.m.jnt_dofadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in ("shoulder_lift", "elbow_flex")]
        self.wrist = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "wrist")
        self.jacp = np.zeros((3, self.m.nv))

    def wrist_xz(self, lift, elbow):
        self.d.qpos[:] = 0
        self.d.qpos[self.q_adr["shoulder_lift"]] = lift
        self.d.qpos[self.q_adr["elbow_flex"]] = elbow
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)  # needed by mj_jacBody
        p = self.d.xpos[self.wrist]
        return np.array([p[0], p[2]])

    def solve(self, target_xz, lift, elbow, iters=30, damping=1e-3):
        lo = np.array([JOINT_LIMITS_RAD["shoulder_lift"][0], JOINT_LIMITS_RAD["elbow_flex"][0]])
        hi = np.array([JOINT_LIMITS_RAD["shoulder_lift"][1], JOINT_LIMITS_RAD["elbow_flex"][1]])
        q = np.array([lift, elbow], dtype=float)
        for _ in range(iters):
            err = target_xz - self.wrist_xz(*q)
            if np.linalg.norm(err) < 1e-4:
                break
            mujoco.mj_jacBody(self.m, self.d, self.jacp, None, self.wrist)
            J = self.jacp[[0, 2]][:, self.dof]
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(2), err)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lo, hi)
        return q

    def tip_xz(self, lift, elbow, wrist_flex):
        """CONTROL_POINT in the arm's vertical plane (pan=0, roll=0)."""
        self.d.qpos[:] = 0
        self.d.qpos[self.q_adr["shoulder_lift"]] = lift
        self.d.qpos[self.q_adr["elbow_flex"]] = elbow
        self.d.qpos[self.q_adr["wrist_flex"]] = wrist_flex
        mujoco.mj_kinematics(self.m, self.d)
        g = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        p = self.d.xpos[g] + self.d.xmat[g].reshape(3, 3) @ CONTROL_POINT
        return np.array([p[0], p[2]])

    _lut = None   # shared (lift, elbow, wrist_flex) samples -> tip, for restarting a stalled solve

    def _table(self):
        if PlanarIK._lut is None:
            names = ("shoulder_lift", "elbow_flex", "wrist_flex")
            g = [np.linspace(*JOINT_LIMITS_RAD[j], 31) for j in names]
            Q = np.array(np.meshgrid(*g, indexing="ij")).reshape(3, -1).T
            PlanarIK._lut = (Q, np.array([self.tip_xz(*q) for q in Q]))
        return PlanarIK._lut

    def solve_tip(self, target_xz, phi_target, q0, w_pitch=0.01):
        """solve_tip_local from q0; if that stalls short of the target (joint limits can trap a
        local solver), restart from the table sample nearest the target that keeps the gripper
        pitch closest to phi_target and the arm closest to q0, and keep the better result."""
        q = self.solve_tip_local(target_xz, phi_target, q0, w_pitch=w_pitch)
        err = np.linalg.norm(self.tip_xz(*q) - target_xz)
        if err < 2e-3:
            return q
        last = getattr(self, "_failed", None)   # same out-of-reach target as last time: don't retry
        if last is not None and np.linalg.norm(last - target_xz) < 0.003:
            return q
        Q, T = self._table()
        d = np.linalg.norm(T - target_xz, axis=1)
        near = np.flatnonzero(d < 0.015)
        if not len(near):
            near = np.argsort(d)[:20]
        cost = (np.abs(Q[near].sum(1) - phi_target) + 0.3 * np.linalg.norm(Q[near] - q0, axis=1)
                + 20.0 * d[near])
        q2 = self.solve_tip_local(target_xz, phi_target, Q[near[np.argmin(cost)]], w_pitch=w_pitch)
        err2 = np.linalg.norm(self.tip_xz(*q2) - target_xz)
        self._failed = np.array(target_xz, float) if min(err, err2) > 2e-3 else None
        return q2 if err2 < err - 1e-4 else q

    def solve_tip_local(self, target_xz, phi_target, q0, iters=60, w_pitch=0.01, damping=1e-6):
        """IK for the gripper TIP over (shoulder_lift, elbow_flex, wrist_flex).
        Position comes first; the gripper's absolute pitch phi = lift + elbow + wrist_flex is a
        soft goal, weighted w_pitch metres per radian. Where the tip can be reached at the
        requested pitch, both are met exactly; where joint limits forbid that (e.g. pulling
        back low with the gripper pointing forward), the gripper tilts as little as needed."""
        names = ("shoulder_lift", "elbow_flex", "wrist_flex")
        lo = np.array([JOINT_LIMITS_RAD[j][0] for j in names])
        hi = np.array([JOINT_LIMITS_RAD[j][1] for j in names])
        q = np.clip(np.array(q0, dtype=float), lo, hi)
        target_xz = np.asarray(target_xz, float)
        eps = 1e-5
        for _ in range(iters):
            tip = self.tip_xz(*q)
            e = np.r_[target_xz - tip, w_pitch * (phi_target - q.sum())]
            if np.linalg.norm(e[:2]) < 2e-5 and abs(e[2]) < w_pitch * 2e-4:
                break
            J = np.zeros((3, 3))
            for k in range(3):
                dq = np.zeros(3)
                dq[k] = eps
                J[:2, k] = (self.tip_xz(*(q + dq)) - tip) / eps
            J[2] = w_pitch
            free = np.ones(3, bool)
            for _ in range(3):   # joints at a limit that would be pushed further out are frozen
                Jf = J * free
                step = Jf.T @ np.linalg.solve(Jf @ Jf.T + damping * np.eye(3), e)
                push_out = ((q <= lo + 1e-6) & (step < 0)) | ((q >= hi - 1e-6) & (step > 0))
                if not (push_out & free).any():
                    break
                free &= ~push_out
            q = np.clip(q + np.clip(step, -0.2, 0.2), lo, hi)
        return q

    def pan_sign(self):
        """+1 if positive shoulder_pan swings the gripper toward the arm's +y (its left)."""
        site = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        ys = []
        for pan in (-0.1, 0.1):
            self.d.qpos[:] = 0
            self.d.qpos[self.q_adr["shoulder_pan"]] = pan
            mujoco.mj_kinematics(self.m, self.d)
            ys.append(self.d.site_xpos[site][1])
        return 1.0 if ys[1] > ys[0] else -1.0


_FIELDS = ("pan", "reach", "height", "pitch", "roll", "grip")

TABLE_CLEARANCE_M = 0.003   # lowest point of the gripper/wrist/pads is kept this far above the table
# Near the table the gripper tilts by itself toward pointing straight down (how a cube is
# grasped), blending in as the tip goes from AUTO_TILT_TOP_M down to AUTO_TILT_FULL_M above the
# table; your own finger tilt still adds on top. Pointing forward while low folds the elbow
# into the shoulder. PITCH_DOWN_RAD = commanded pitch at which the gripper points straight down.
AUTO_TILT_TOP_M, AUTO_TILT_FULL_M = 0.08, 0.04
PITCH_DOWN_RAD = math.radians(65)


class GripperFloor:
    """Lowest point of the arm's lower links (lower arm, wrist, gripper, moving jaw, finger pads)
    for a joint pose, from the same collision geometry the sim uses (dual_scene, arm1). The table
    is the plane z = 0 at the arm's base. Shared by all mappers (built once)."""
    _shared = None
    BODIES = ("lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")

    @classmethod
    def shared(cls):
        if cls._shared is None:
            cls._shared = cls()
        return cls._shared

    def __init__(self):
        from dual_scene import build_model
        m = self.m = build_model()
        self.d = mujoco.MjData(m)
        self.qadr = {j: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"arm1/{j}")] for j in JOINT_NAMES}
        bodies = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"arm1/{b}") for b in self.BODIES}
        self.geoms = []     # (geom id, local points whose lowest one is the geom's lowest point)
        for g in range(m.ngeom):
            if m.geom_bodyid[g] not in bodies or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                h = m.geom_size[g]
                pts = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                pts = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
                # the lowest point in any orientation is a hull vertex: keep the most extreme
                # vertex along 600 spread-out directions (sub-mm error, ~100x fewer points)
                k = np.arange(600) + 0.5
                th, ph = np.arccos(1 - 2 * k / 600), math.pi * (1 + 5 ** 0.5) * k
                dirs = np.c_[np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]
                pts = pts[np.unique(np.argmax(pts @ dirs.T, axis=0))]
            else:
                continue
            self.geoms.append((g, pts))

    def lowest(self, pose):
        for j, v in pose.items():
            self.d.qpos[self.qadr[j]] = v
        mujoco.mj_kinematics(self.m, self.d)
        low = np.inf
        for g, pts in self.geoms:
            z = self.d.geom_xpos[g][2] + pts @ self.d.geom_xmat[g].reshape(3, 3)[2]
            low = min(low, float(z.min()))
        return low


class ArmMapper:
    def __init__(self, ik: PlanarIK):
        self.ik = ik
        self.pan_sign = ik.pan_sign()
        n = NEUTRAL_POSE_RAD
        self.neutral_xz = ik.wrist_xz(n["shoulder_lift"], n["elbow_flex"])
        self.neutral_tip_xz = ik.tip_xz(n["shoulder_lift"], n["elbow_flex"], n["wrist_flex"])
        self._v_cache = {}
        self.base = ArmIntent()     # intent the arm had when the current hand origin was latched
        self.last = ArmIntent()
        self.origin = None
        self.filters = None
        self.q = np.array([n["shoulder_lift"], n["elbow_flex"], n["wrist_flex"]])
        self.phi_neutral = n["shoulder_lift"] + n["elbow_flex"] + n["wrist_flex"]   # gripper's absolute pitch
        self.floor = GripperFloor.shared()

    def relatch(self):
        """Reset: arm back to neutral, next hand pose becomes the reference."""
        self.base, self.origin = ArmIntent(), None
        n = NEUTRAL_POSE_RAD
        self.q = np.array([n["shoulder_lift"], n["elbow_flex"], n["wrist_flex"]])
        self._last_clear = None

    def reindex(self):
        """Keep the arm where it is; the next hand pose becomes the reference."""
        b = self.last
        lo, hi = OFFSET_MIN_M, OFFSET_MAX_M
        self.base = ArmIntent(pan=float(np.clip(b.pan, -PAN_MAX_RAD, PAN_MAX_RAD)),
                              reach=float(np.clip(b.reach, lo[0], hi[0])),
                              height=float(np.clip(b.height, lo[1], hi[1])),
                              pitch=float(np.clip(b.pitch, PITCH_MIN_RAD, PITCH_MAX_RAD)),
                              roll=b.roll, grip=b.grip)
        self.origin = None

    # --- stage 1: hand -> intent (relative to the latched hand origin) --------------------
    def _filter(self, raw, t):
        if self.filters is None or self.origin is None:
            self.filters = {k: OneEuroFilter(t, v, min_cutoff=FILTER[k][0], beta=FILTER[k][1])
                            for k, v in raw.items()}
            return dict(raw)
        out = {}
        for k, v in raw.items():
            if k in ("roll", "pitch"):  # unwrap toward the filtered value
                v = self.filters[k].x_prev + _wrap(v - self.filters[k].x_prev)
            out[k] = self.filters[k](t, v)
        return out

    def features_to_intent(self, h: HandFeatures, dt, t=None):
        self._t = (getattr(self, "_t", 0.0) + max(dt, 1e-3)) if t is None else t
        raw = {"x": h.x, "y": h.y, "log_size": math.log(max(h.size, 1e-6)), "roll": h.roll,
               "grip": h.grip_deg, "pitch": h.pitch}
        f = self._filter(raw, self._t)
        if self.origin is None:
            self.origin = dict(f)
        o, b = self.origin, self.base
        it = ArmIntent(
            pan=b.pan + float(-(f["x"] - o["x"]) * PAN_GAIN_RAD_PER_IMG) * self.pan_sign,
            reach=b.reach + REACH_GAIN_M * (math.exp(f["log_size"] - o["log_size"]) - 1.0),
            height=b.height - (f["y"] - o["y"]) * HEIGHT_GAIN_M_PER_IMG,
            pitch=b.pitch + PITCH_DIRECTION * PITCH_GAIN * _wrap(f["pitch"] - o["pitch"]),
            roll=b.roll + ROLL_DIRECTION * ROLL_GAIN * _wrap(f["roll"] - o["roll"]),
            grip=(min(max(f["grip"], GRIP_CLOSED_DEG), GRIP_OPEN_DEG) - GRIP_CLOSED_DEG) / (GRIP_OPEN_DEG - GRIP_CLOSED_DEG),
        )
        return it

    # --- stage 2: intent -> joints -----------------------------------------------------
    def _tip_from_wrist(self, pitch):
        """Tip - wrist in the arm plane. Pitch-hold keeps the gripper's absolute pitch fixed
        while lift/elbow move, so this depends only on the commanded pitch."""
        key = round(pitch, 4)
        v = self._v_cache.get(key)
        if v is None:
            n = NEUTRAL_POSE_RAD
            v = self.ik.tip_xz(n["shoulder_lift"], n["elbow_flex"], n["wrist_flex"] + pitch) - self.neutral_xz
            if len(self._v_cache) > 5000:
                self._v_cache.clear()
            self._v_cache[key] = v
        return v

    def intent_to_pose(self, it: ArmIntent):
        self.last = it
        offset = np.clip(np.array([it.reach, it.height]), OFFSET_MIN_M, OFFSET_MAX_M)
        tip_z = self.neutral_tip_xz[1] + offset[1]
        s_auto = float(np.clip((AUTO_TILT_TOP_M - tip_z) / (AUTO_TILT_TOP_M - AUTO_TILT_FULL_M), 0.0, 1.0))
        self.auto_tilt = s_auto * PITCH_DOWN_RAD
        pitch = float(np.clip(it.pitch + self.auto_tilt, PITCH_MIN_RAD, PITCH_MAX_RAD))
        # tip position is the priority; the gripper keeps its pitch (pitch-hold + commanded
        # pitch) wherever the joint limits allow, and tilts only as much as needed elsewhere
        n = NEUTRAL_POSE_RAD
        self.floor_lift = 0.0
        for _ in range(4):
            self.q = self.ik.solve_tip(self.neutral_tip_xz + offset, self.phi_neutral + pitch, self.q)
            pose = self._pose(it, *self.q)
            # never push the gripper into the table: raise the target by however much its lowest
            # point (which depends on tilt, twist and opening) would go below the clearance
            low = self.floor.lowest(pose)
            if low >= TABLE_CLEARANCE_M - 5e-4:
                break
            offset = offset + np.array([0.0, TABLE_CLEARANCE_M - low])
            self.floor_lift += TABLE_CLEARANCE_M - low
        else:   # still too low after 4 tries (target out of reach): keep the last pose that was clear
            if getattr(self, "_last_clear", None) is not None:
                pose, offset, self.q = self._last_clear
        if self.floor.lowest(pose) >= TABLE_CLEARANCE_M - 5e-4:
            self._last_clear = (dict(pose), offset.copy(), self.q.copy())
        self.pitch_dev = float(self.q.sum() - (self.phi_neutral + pitch))   # forced tilt, rad
        return clip_pose(pose), offset

    def _pose(self, it, lift, elbow, wrist):
        n = NEUTRAL_POSE_RAD
        pose = {
            "shoulder_pan": n["shoulder_pan"] + float(np.clip(it.pan, -PAN_MAX_RAD, PAN_MAX_RAD)),
            "shoulder_lift": lift,
            "elbow_flex": elbow,
            "wrist_flex": wrist,
            "wrist_roll": n["wrist_roll"] + it.roll,
            "gripper": GRIPPER_CLOSED_RAD + (GRIPPER_OPEN_RAD - GRIPPER_CLOSED_RAD) * float(np.clip(it.grip, 0.0, 1.0)),
        }
        return pose

    def update(self, h: HandFeatures, dt, t=None):
        return self.intent_to_pose(self.features_to_intent(h, dt, t))

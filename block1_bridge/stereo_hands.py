"""Stereo hand source: two calibrated cameras -> 3D hand -> ArmIntent, 1:1 in metres.

Uses SO101_Human_Teleop/calibration/data/stereo_calib.json (cameras) and basis_vectors.json
("forward" = your reach direction, "up"). All hand motion is expressed in that operator frame:
  right   = forward x up      (your right)
  forward = toward the arm's front, up = up.

Mapping (relative, re-centred exactly like the single-camera mapper):
  wrist moves d cm forward / left / up  -> gripper tip moves SCALE*d cm forward / left / up,
                                           in a fixed CARTESIAN frame (pan + reach from x/y).
  fingers tilt down (wrist->middle knuckle in the forward-up plane) -> gripper pitch.
  palm twist about the fingers' direction -> wrist_roll.
  thumb tip - wrist - middle tip angle (3D) -> gripper open/close.

Hands are matched between the cameras by how well their wrist sight lines meet ("ray miss");
pairs that miss by more than --max-miss are rejected (= hand not tracked this frame -> HOLD).
"""
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from hand_mapping import FILTER, OneEuroFilter, ArmIntent, ArmMapper, PAN_MAX_RAD, _wrap, GRIP_CLOSED_DEG, \
    GRIP_OPEN_DEG, PITCH_GAIN, PITCH_DIRECTION
from schema import HAND_TO_ARM

TELEOP = Path(__file__).resolve().parent.parent / "SO101_Human_Teleop"
WRIST, THUMB_TIP, INDEX_MCP, MIDDLE_MCP, MIDDLE_TIP, PINKY_MCP = 0, 4, 5, 9, 12, 17
STEREO_ROLL_DIRECTION = 1.0      # flip if wrist_roll turns opposite to your hand
STEREO_FILTER = {"r": (1.5, 8.0), "u": (1.5, 8.0), "f": (1.5, 8.0)}   # metres; One-Euro (min_cutoff, beta)


@dataclass
class StereoFeatures:
    """One hand in the operator frame. x/y/size are kept for logging compatibility:
    x = right (m), y = up (m), size = forward (m)."""
    x: float
    y: float
    size: float
    roll: float        # rad, palm twist about the fingers' direction (absolute, see _roll)
    pitch: float       # rad, 0 = fingers up, +90 deg = fingers pointing forward
    grip_deg: float
    conf: float
    miss_m: float = 0.0


def load_basis(path):
    import json
    d = json.load(open(path))
    f = np.array(d["forward"]["unit"], float)
    u = np.array(d["up"]["unit"], float)
    u = u - (u @ f) * f                      # make exactly perpendicular, keep forward as measured
    u /= np.linalg.norm(u)
    r = np.cross(f, u)
    return np.stack([r, u, f])               # rows: right, up, forward (camera-A coords -> operator)


def triangulate(calib, pa, pb):
    """Vectorised closest approach of sight lines. pa, pb: (N,2) pixels.
    Returns (N,3) points in camera-A frame and (N,) miss distances (m)."""
    ca, cb = calib["camera_a"], calib["camera_b"]
    na = cv2.undistortPoints(pa.reshape(-1, 1, 2).astype(np.float64), ca["camera_matrix"], ca["dist_coeffs"]).reshape(-1, 2)
    nb = cv2.undistortPoints(pb.reshape(-1, 1, 2).astype(np.float64), cb["camera_matrix"], cb["dist_coeffs"]).reshape(-1, 2)
    R, T = calib["R"], calib["T"].ravel()
    ob = -R.T @ T
    da = np.c_[na, np.ones(len(na))]
    db = np.c_[nb, np.ones(len(nb))] @ R          # rows: R.T @ v
    da /= np.linalg.norm(da, axis=1, keepdims=True)
    db /= np.linalg.norm(db, axis=1, keepdims=True)
    w = -ob
    b = np.sum(da * db, 1)
    d, e = da @ w, db @ w
    den = np.maximum(1.0 - b * b, 1e-9)
    s, t = (b * e - d) / den, (e - b * d) / den
    p1, p2 = da * s[:, None], ob + db * t[:, None]
    return (p1 + p2) / 2, np.linalg.norm(p1 - p2, axis=1)


def _angle(a, v, b):
    v1, v2 = a - v, b - v
    c = v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _roll(d, a):
    """Angle of the across-palm vector a about the fingers' direction d, measured from 'up'
    projected perpendicular to d (or 'forward' when the fingers point up)."""
    d = d / (np.linalg.norm(d) + 1e-9)
    ref = np.array([0.0, 1.0, 0.0]) if abs(d[1]) < 0.8 else np.array([0.0, 0.0, 1.0])
    ref = ref - (ref @ d) * d
    ap = a - (a @ d) * d
    return math.atan2(d @ np.cross(ref, ap), ref @ ap)


def features_from_3d(P, conf, miss):
    """P: (21,3) landmarks in the operator frame (right, up, forward)."""
    d = P[MIDDLE_MCP] - P[WRIST]
    return StereoFeatures(
        x=float(P[WRIST, 0]), y=float(P[WRIST, 1]), size=float(P[WRIST, 2]),
        roll=_roll(d, P[PINKY_MCP] - P[INDEX_MCP]),
        pitch=math.atan2(d[2], d[1]),
        grip_deg=_angle(P[THUMB_TIP], P[WRIST], P[MIDDLE_TIP]),
        conf=conf, miss_m=float(miss))


ARM_COLOR = {"arm1": (255, 160, 0), "arm2": (0, 200, 255)}   # same as the node's
CONN = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20))


def _draw(img, px, color):
    for i, j in CONN:
        cv2.line(img, tuple(px[i].astype(int)), tuple(px[j].astype(int)), color, 2)


PALM_IDX = [WRIST, INDEX_MCP, MIDDLE_MCP, 13, PINKY_MCP]
TRACK_KEEP_S = 0.6      # a hand gone longer than this loses its arm assignment
TRACK_JUMP_M = 0.15     # one hand: keep its arm only if it is within this of where that arm's hand was


class _Detector(threading.Thread):
    """One camera: grab each NEW frame, run MediaPipe, keep (ts, frame, hands) for the last ~1.5 s.
    One thread per camera, so both cameras are processed in parallel at their own frame rate."""

    def __init__(self, cap, det, mp):
        super().__init__(daemon=True)
        self.cap, self.det, self.mp = cap, det, mp
        self.results = deque(maxlen=45)
        self.cond = threading.Condition()
        self.running = True
        self.last_ms = -1
        self.det_s = deque(maxlen=60)

    def run(self):
        last_ts = None
        while self.running:
            ok, frame, ts = self.cap.read_with_ts()
            if not ok or ts == last_ts:
                time.sleep(0.002)
                continue
            last_ts = ts
            t0 = time.perf_counter()
            ms = max(int(ts * 1000), self.last_ms + 1)
            self.last_ms = ms
            h, w = frame.shape[:2]
            res = self.det.detect_for_video(
                self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ms)
            hands = [(np.array([[lm.x * w, lm.y * h] for lm in lms]), hd[0].category_name, hd[0].score)
                     for lms, hd in zip(res.hand_landmarks, res.handedness)]
            self.det_s.append(time.perf_counter() - t0)
            with self.cond:
                self.results.append((ts, frame, hands))
                self.cond.notify_all()

    def snapshot(self):
        with self.cond:
            return list(self.results)


class StereoHands:
    """poll() -> (preview_frame_or_None, {arm: (StereoFeatures, landmarks_px_in_preview)}, ts).

    Hand -> arm assignment is kept from frame to frame (nearest to where each arm's hand was),
    so crossing or briefly losing a hand does not swap the arms. New hands: with two hands,
    the one on your left drives arm1; a single new hand uses MediaPipe's left/right label.
    Camera B (phone) frames arrive later than camera A's: each B result is paired with the A
    result captured at the same moment, using a delay that is measured automatically while
    you move (or fixed with a_delay_ms)."""

    def __init__(self, cam_a, cam_b, model, calib_path=None, basis_path=None, a_delay_ms=None,
                 max_miss_m=0.04, max_frame_age=0.4, fresh_laptop=True):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        from lib.vision.camera_pair import LatestFrameCapture
        from lib.vision.load_calibration import load_stereo_calibration

        calib_path = calib_path or TELEOP / "calibration/data/stereo_calib.json"
        basis_path = basis_path or TELEOP / "calibration/data/basis_vectors.json"
        self.calib = load_stereo_calibration(str(calib_path))
        self.M = load_basis(str(basis_path))
        mk = lambda: vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO, num_hands=2))
        def open_cam(c):
            if isinstance(c, str) and c.startswith("http") and not getattr(self, "opencv_http", False):
                from mjpeg_capture import MjpegCapture   # lower latency than OpenCV for MJPEG over HTTP
                return MjpegCapture(c).start()
            return LatestFrameCapture(c, width=640, height=480, fps=30).start()
        self.caps = [open_cam(c) for c in (cam_a, cam_b)]
        self.workers = []
        t_end = time.monotonic() + 6.0
        while time.monotonic() < t_end and not all(c.read()[0] for c in self.caps):
            time.sleep(0.05)
        if not all(c.read()[0] for c in self.caps):
            self.close()
            raise SystemExit(f"No frames from camera A {cam_a!r} and/or B {cam_b!r}")
        for i, c in enumerate(("a", "b")):
            sz = tuple(self.calib[f"camera_{c}"]["image_size"])
            got = self.caps[i].read()[1].shape[1::-1]
            if tuple(got) != sz:
                self.close()
                raise SystemExit(f"camera {c.upper()} gives {got}, calibration was {sz} - recalibrate or fix resolution")
        self.workers = [_Detector(c, mk(), mp) for c in self.caps]
        for wk in self.workers:
            wk.start()
        self.auto_delay = a_delay_ms is None
        self.delay = 0.0 if a_delay_ms is None else a_delay_ms / 1000.0
        self.delay_samples = deque(maxlen=40)
        self.max_miss, self.max_age = max_miss_m, max_frame_age
        self.fresh_laptop = fresh_laptop
        self.last_b_ts = 0.0
        self.track = {}                     # arm -> (wrist position in operator frame, time, velocity)
        self.n_out, self.t_report = 0, time.monotonic()

    # --- pieces -------------------------------------------------------------------------
    def _palm_miss(self, pa, pb):
        return float(np.median(triangulate(self.calib, pa[PALM_IDX], pb[PALM_IDX])[1]))

    def _update_delay(self, tb, hb, results_a):
        """While one hand moves, find which A frame best agrees with this B frame."""
        if len(hb) != 1:
            return
        win = [(ta, h) for ta, _, h in results_a if tb - 0.45 <= ta <= tb + 0.05 and len(h) == 1]
        if len(win) < 6:
            return
        speed = np.linalg.norm(win[-1][1][0][0][WRIST] - win[0][1][0][0][WRIST]) / max(win[-1][0] - win[0][0], 1e-3)
        if speed < 150:                       # px/s: a still hand agrees with every frame
            return
        misses = [self._palm_miss(h[0][0], hb[0][0]) for _, h in win]
        k = int(np.argmin(misses))
        if 0 < k < len(win) - 1 and misses[k] < self.max_miss:      # a real minimum, not the window edge
            self.delay_samples.append(tb - win[k][0])
            if len(self.delay_samples) >= 5:
                self.delay = float(np.clip(np.median(self.delay_samples), 0.0, 0.4))

    def _assign(self, matched, now):
        """matched: [(Po, ...)] -> {arm: index}. Keep each arm on the hand nearest where its hand
        should be now (last position + velocity), so hands passing close by do not swap."""
        recent = {a: p + v * (now - t) for a, (p, t, v) in self.track.items() if now - t < TRACK_KEEP_S}
        wr = [m[0][WRIST] for m in matched]
        if len(matched) == 2:
            if len(recent) == 2:
                c0 = np.linalg.norm(wr[0] - recent["arm1"]) + np.linalg.norm(wr[1] - recent["arm2"])
                c1 = np.linalg.norm(wr[1] - recent["arm1"]) + np.linalg.norm(wr[0] - recent["arm2"])
                return {"arm1": 0, "arm2": 1} if c0 <= c1 else {"arm1": 1, "arm2": 0}
            if len(recent) == 1:
                (a, p), = recent.items()
                k = int(np.argmin([np.linalg.norm(w - p) for w in wr]))
                return {a: k, ("arm2" if a == "arm1" else "arm1"): 1 - k}
            left = int(np.argmin([w[0] for w in wr]))      # further to your left -> your left hand
            return {"arm1": left, "arm2": 1 - left}
        if len(matched) == 1:
            near = [(np.linalg.norm(wr[0] - p), a) for a, p in recent.items()]
            if near and min(near)[0] < TRACK_JUMP_M:
                return {min(near)[1]: 0}
            label = matched[0][3][1]          # MediaPipe label on the UNMIRRORED laptop frame is swapped
            arm = HAND_TO_ARM.get({"Left": "Right", "Right": "Left"}.get(label))
            other = [a for a in recent if a != arm]
            if arm in recent and other:       # that arm is busy with another, recent hand: take the free one
                arm = other[0] if np.linalg.norm(wr[0] - recent[arm]) > TRACK_JUMP_M else arm
            return {arm: 0} if arm else {}
        return {}

    def _freshen(self, P, pa, latest_a):
        """Laptop-camera depth from stereo (older, paired with the phone), but left/right/up/down
        from the NEWEST laptop frame: re-cast each landmark along its new laptop sight line at the
        stereo depth. The laptop faces you, so those directions need no second view."""
        ta_new, _, h_new = latest_a
        if not h_new:
            return P
        k = int(np.argmin([np.linalg.norm(h[0][WRIST] - pa[WRIST]) for h in h_new]))
        if np.linalg.norm(h_new[k][0][WRIST] - pa[WRIST]) > 80:      # px: not the same hand
            return P
        ca = self.calib["camera_a"]
        n = cv2.undistortPoints(h_new[k][0].reshape(-1, 1, 2).astype(np.float64), ca["camera_matrix"],
                                ca["dist_coeffs"]).reshape(-1, 2)
        z = P[:, 2:3]
        return np.c_[n * z, z]

    def _update_tracks(self, assign, matched, now):
        for arm, k in assign.items():
            p = matched[k][0][WRIST].copy()
            if arm in self.track and 1e-3 < now - self.track[arm][1] < TRACK_KEEP_S:
                p0, t0, v0 = self.track[arm]
                v = 0.5 * v0 + 0.5 * (p - p0) / (now - t0)
            else:
                v = np.zeros(3)
            self.track[arm] = (p, now, v)

    # --- main ---------------------------------------------------------------------------
    def poll(self, wait_s=0.05):
        wb = self.workers[1]
        with wb.cond:
            if not wb.results or wb.results[-1][0] <= self.last_b_ts:
                wb.cond.wait(wait_s)
            if not wb.results or wb.results[-1][0] <= self.last_b_ts:
                return None, {}, self.last_b_ts
            tb, fb, hb = wb.results[-1]
        now = time.monotonic()
        self.last_b_ts = tb
        if now - tb > self.max_age:
            return None, {}, tb
        results_a = self.workers[0].snapshot()
        if not results_a:
            return None, {}, tb
        if self.auto_delay:
            self._update_delay(tb, hb, results_a)
        ta, fa, ha = min(results_a, key=lambda r: abs(r[0] - (tb - self.delay)))

        # pair hands across the cameras: best total palm agreement
        cand = sorted((self._palm_miss(pa, pb), i, j) for i, (pa, _, _) in enumerate(ha) for j, (pb, _, _) in enumerate(hb))
        used_a, used_b, matched = set(), set(), []
        for miss, i, j in cand:
            if miss > self.max_miss or i in used_a or j in used_b:
                continue
            used_a.add(i), used_b.add(j)
            P, m = triangulate(self.calib, ha[i][0], hb[j][0])
            if self.fresh_laptop and results_a[-1][0] > ta:
                P = self._freshen(P, ha[i][0], results_a[-1])
            matched.append((P @ self.M.T, float(np.median(m)), min(ha[i][2], hb[j][2]), ha[i], hb[j][0]))

        assign = self._assign(matched, now)
        self._update_tracks(assign, matched, now)

        # preview: laptop view mirrored (like a mirror) | phone view
        w = fa.shape[1]
        fa_v, fb_v = fa.copy(), fb.copy()
        for i, (pa, _, _) in enumerate(ha):      # grey: seen by one camera only / not matched
            if i not in used_a:
                _draw(fa_v, pa, (150, 150, 150))
        for j, (pb, _, _) in enumerate(hb):
            if j not in used_b:
                _draw(fb_v, pb, (150, 150, 150))
        prev = np.hstack([cv2.flip(fa_v, 1), fb_v])
        cv2.putText(prev, f"phone delay {1000 * self.delay:.0f} ms{' (auto)' if self.auto_delay else ''}",
                    (w + 10, prev.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        out = {}
        for arm, k in assign.items():
            Po, m, conf, (pa, _, _), pxb = matched[k]
            _draw(prev[:, w:], pxb, ARM_COLOR.get(arm, (0, 255, 0)))
            px = pa.copy()
            px[:, 0] = w - px[:, 0]
            out[arm] = (features_from_3d(Po, conf, m), px)

        self.n_out += 1
        if now - self.t_report > 5.0:
            rate = self.n_out / (now - self.t_report)
            dets = [1000 * np.median(wk.det_s) if wk.det_s else 0 for wk in self.workers]
            print(f"stereo: {rate:.1f} updates/s | detection laptop {dets[0]:.0f} ms, phone {dets[1]:.0f} ms | "
                  f"phone delay {1000 * self.delay:.0f} ms{' (auto, %d samples)' % len(self.delay_samples) if self.auto_delay else ''}",
                  flush=True)
            self.n_out, self.t_report = 0, now
        return prev, out, tb

    def close(self):
        for wk in self.workers:
            wk.running = False
        for wk in self.workers:
            wk.join(timeout=1.0)
            wk.det.close()
        for c in self.caps:
            c.release()


class StereoArmMapper(ArmMapper):
    """Same IK, bounds, re-centring and NEUTRAL behaviour as ArmMapper; only hand -> intent differs."""

    def __init__(self, ik, scale=1.0):
        super().__init__(ik)
        self.scale = scale
        # neutral tip distance from the shoulder_pan axis (m): the axis sits forward of the
        # base origin, and the tip swings around IT when panning
        import mujoco
        mujoco.mj_resetData(ik.m, ik.d)
        mujoco.mj_kinematics(ik.m, ik.d)
        j = mujoco.mj_name2id(ik.m, mujoco.mjtObj.mjOBJ_JOINT, "shoulder_pan")
        self.tip_x0 = float(self.neutral_tip_xz[0] - ik.d.xanchor[j][0])

    def _filter(self, raw, t):
        if self.filters is None or self.origin is None:
            cfg = {**FILTER, **STEREO_FILTER}
            self.filters = {k: OneEuroFilter(t, v, min_cutoff=cfg[k][0], beta=cfg[k][1]) for k, v in raw.items()}
            return dict(raw)
        out = {}
        for k, v in raw.items():
            if k in ("roll", "pitch"):
                v = self.filters[k].x_prev + _wrap(v - self.filters[k].x_prev)
            out[k] = self.filters[k](t, v)
        return out

    def features_to_intent(self, h: StereoFeatures, dt, t=None):
        self._t = (getattr(self, "_t", 0.0) + max(dt, 1e-3)) if t is None else t
        raw = {"r": h.x, "u": h.y, "f": h.size, "roll": h.roll, "pitch": h.pitch, "grip": h.grip_deg}
        f = self._filter(raw, self._t)
        if self.origin is None:
            self.origin = dict(f)
        o, b = self.origin, self.base
        s = self.scale
        # tip position at the latch, top view, in the arm's frame (x forward, y left)
        left_angle_b = b.pan * self.pan_sign                  # joint angle -> angle toward the arm's left
        rad_b = self.tip_x0 + b.reach
        x = rad_b * math.cos(left_angle_b) + s * (f["f"] - o["f"])
        y = rad_b * math.sin(left_angle_b) - s * (f["r"] - o["r"])   # your right = arm's right (-y)
        left_angle = float(np.clip(math.atan2(y, x), -PAN_MAX_RAD, PAN_MAX_RAD))
        return ArmIntent(
            pan=left_angle * self.pan_sign,
            reach=math.hypot(x, y) - self.tip_x0,
            height=b.height + s * (f["u"] - o["u"]),
            pitch=b.pitch + PITCH_DIRECTION * PITCH_GAIN * _wrap(f["pitch"] - o["pitch"]),
            roll=b.roll + STEREO_ROLL_DIRECTION * _wrap(f["roll"] - o["roll"]),
            grip=(min(max(f["grip"], GRIP_CLOSED_DEG), GRIP_OPEN_DEG) - GRIP_CLOSED_DEG) / (GRIP_OPEN_DEG - GRIP_CLOSED_DEG),
        )

"""ROS 2 node: laptop camera -> two-hand tracking -> /so101/arm{1,2}/joint_command (sim only).

Left hand -> arm1, right hand -> arm2. See schema.py for units, bounds and modes.
Keys (camera window): q quit | n toggle NEUTRAL (both arms) | c reset arms to neutral + re-latch.
Re-centring: take a hand out of view and bring it back -> that arm stays put and the hand's new
position becomes the reference (like lifting a mouse), so you never run out of camera frame.

  python block1_bridge/hand_teleop_node.py --cam 0
  python block1_bridge/hand_teleop_node.py --source stereo --cam 0 --cam-b http://127.0.0.1:8080/video
  python block1_bridge/hand_teleop_node.py --source synthetic --headless   # no camera
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String

HERE = Path(__file__).resolve().parent
TELEOP = HERE.parent / "SO101_Human_Teleop"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TELEOP))

from hand_mapping import ArmMapper, HandFeatures, PlanarIK, palm_scale  # noqa: E402
from schema import (ARMS, HAND_TIMEOUT_S, HAND_TO_ARM, JOINT_NAMES, NEUTRAL_POSE_RAD, PUBLISH_HZ,  # noqa: E402
                    clip_pose, rate_limit, status_json, topic)

WRIST, THUMB_TIP, INDEX_MCP, MIDDLE_MCP, MIDDLE_TIP, PINKY_MCP = 0, 4, 5, 9, 12, 17
CONN = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20))
COLOR = {"arm1": (255, 160, 0), "arm2": (0, 200, 255)}


def angle_deg(a, v, b):
    v1, v2 = a - v, b - v
    c = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


class CameraHands:
    """Latest-frame camera + MediaPipe (num_hands=2). Frame is mirrored, so MediaPipe's
    Left/Right labels match the operator's real hands. Single camera = 2D only."""

    def __init__(self, cam, model, mirror=True, max_frame_age=0.3, hfov_deg=70.0):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        from lib.vision.camera_pair import LatestFrameCapture

        self.mp = mp
        self.det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO, num_hands=2))
        self.cap = LatestFrameCapture(cam, width=640, height=480, fps=30).start()
        self.mirror, self.max_age, self.last_ts = mirror, max_frame_age, 0.0
        self.hfov, self.f_px = hfov_deg, None  # focal length from the horizontal field of view
        t_end = time.monotonic() + 5.0
        while time.monotonic() < t_end and not self.cap.read()[0]:
            time.sleep(0.05)
        if not self.cap.read()[0]:
            self.close()
            raise SystemExit(f"No frames from camera {cam!r} (is another program, e.g. a running "
                             f"hand_teleop_node.py, using it?)")

    def poll(self):
        """Returns (frame_or_None, {arm: (HandFeatures, landmarks_px)}, frame_ts).
        frame is None when no NEW, FRESH frame arrived (stalled stream -> arms go to HOLD)."""
        ok, frame, ts = self.cap.read_with_ts()
        if not ok or ts == self.last_ts or time.monotonic() - ts > self.max_age:
            return None, {}, ts
        self.last_ts = ts
        if self.mirror:
            frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        res = self.det.detect_for_video(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
            int(ts * 1000))
        hands = {}
        for lms, hd, wl in zip(res.hand_landmarks, res.handedness, res.hand_world_landmarks):
            arm = HAND_TO_ARM.get(hd[0].category_name)
            score = hd[0].score
            if arm is None or (arm in hands and hands[arm][0].conf >= score):
                continue  # two hands with the same label: keep the more confident one
            px = np.array([[lm.x * w, lm.y * h] for lm in lms])
            wxyz = np.array([[p.x, p.y, p.z] for p in wl])
            scale = palm_scale(px, wxyz, self.f_px or 0.5 * w / math.tan(math.radians(self.hfov) / 2))
            if not math.isfinite(scale):
                continue
            v = px[PINKY_MCP] - px[INDEX_MCP]
            hands[arm] = (HandFeatures(
                x=px[WRIST, 0] / w, y=px[WRIST, 1] / h,
                size=scale / h,  # tilt-invariant, see palm_scale
                roll=math.atan2(v[1], v[0]),
                grip_deg=angle_deg(px[THUMB_TIP], px[WRIST], px[MIDDLE_TIP]),
                conf=score,
                # world landmarks: metres, x right / y down / z away from camera. Fingers up = 0,
                # fingers tilted toward the camera = +.
                pitch=math.atan2(-(wl[MIDDLE_MCP].z - wl[WRIST].z), -(wl[MIDDLE_MCP].y - wl[WRIST].y))), px)
        return frame, hands, ts

    def close(self):
        self.cap.release()
        self.det.close()


class SyntheticHands:
    """Two fake hands moving smoothly, for testing the loop without a camera. The right
    hand disappears for 1.5 s every 8 s to exercise HOLD."""

    def __init__(self):
        self.t0 = time.monotonic()

    def poll(self):
        t = time.monotonic() - self.t0
        now = time.monotonic()
        hands = {"arm1": (HandFeatures(0.30 + 0.08 * math.sin(0.6 * t), 0.5 - 0.12 * math.sin(0.9 * t),
                                       0.12 * (1 + 0.2 * math.sin(0.5 * t)), 0.6 * math.sin(0.7 * t),
                                       52 + 38 * math.sin(1.3 * t), 0.95), None)}
        if (t % 8.0) < 6.5:
            hands["arm2"] = (HandFeatures(0.70 - 0.08 * math.sin(0.6 * t), 0.5 + 0.12 * math.sin(0.9 * t),
                                          0.12, -0.6 * math.sin(0.7 * t), 52 - 38 * math.sin(1.3 * t), 0.95), None)
        time.sleep(1.0 / 30)
        return None, hands, now

    def close(self):
        pass


class HandTeleopNode(Node):
    def __init__(self):
        super().__init__("so101_hand_teleop")
        self.cmd_pub = {a: self.create_publisher(JointState, topic(a, "joint_command"), 10) for a in ARMS}
        self.st_pub = {a: self.create_publisher(String, topic(a, "status"), 10) for a in ARMS}

    def publish(self, arm, pose, status):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(JOINT_NAMES)
        msg.position = [float(pose[j]) for j in JOINT_NAMES]
        self.cmd_pub[arm].publish(msg)
        self.st_pub[arm].publish(String(data=status))


PHASES = {"0": "free", "1": "LEFT-RIGHT only", "2": "UP-DOWN only", "3": "TOWARD-AWAY from camera only",
          "4": "tilt fingers toward/away (pitch)", "5": "twist wrist (roll)", "6": "open-close hand"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=("camera", "stereo", "synthetic"), default="camera")
    p.add_argument("--cam-b", default="http://127.0.0.1:8080/video",
                   help="Stereo: second camera (calibrated as camera B), device index or URL.")
    p.add_argument("--stereo-scale", type=float, default=1.0,
                   help="Stereo: gripper metres per hand metre (1.0 = 1:1).")
    p.add_argument("--a-delay-ms", type=float, default=None,
                   help="Stereo: fix the phone lag (pair each camera-B frame with the camera-A frame this much "
                        "older). Default: measured automatically while you move.")
    p.add_argument("--no-fresh-laptop", action="store_true",
                   help="Stereo: use only phone-paired laptop frames (slower response, for comparison).")
    p.add_argument("--max-miss", type=float, default=0.04,
                   help="Stereo: reject a hand if the two cameras' sight lines miss by more than this (m).")
    p.add_argument("--cam", default="0", help="Device index or stream URL.")
    p.add_argument("--model", default=str(TELEOP / "models" / "hand_landmarker.task"))
    p.add_argument("--no-mirror", action="store_true")
    p.add_argument("--hfov", type=float, default=70.0,
                   help="Camera horizontal field of view (deg), for the tilt-corrected reach estimate.")
    p.add_argument("--headless", action="store_true", help="No window (keys unavailable).")
    p.add_argument("--seconds", type=float, default=0, help="Auto-stop after N s (0 = run until q / Ctrl-C).")
    p.add_argument("--log", default="", metavar="CSV",
                   help="Write per-frame hand features, intent and commands to CSV. Keys 0-9 tag the test phase.")
    p.add_argument("--start-neutral", action="store_true",
                   help="Start in NEUTRAL: publish only the neutral pose until 'n' is pressed.")
    a = p.parse_args()

    if a.source == "stereo":
        from stereo_hands import StereoHands
        src = StereoHands(int(a.cam) if a.cam.isdigit() else a.cam, int(a.cam_b) if a.cam_b.isdigit() else a.cam_b,
                          a.model, a_delay_ms=a.a_delay_ms, max_miss_m=a.max_miss, fresh_laptop=not a.no_fresh_laptop)
    elif a.source == "camera":
        src = CameraHands(int(a.cam) if a.cam.isdigit() else a.cam, a.model, mirror=not a.no_mirror,
                          hfov_deg=a.hfov)
    else:
        src = SyntheticHands()

    rclpy.init()
    node = HandTeleopNode()
    ik = PlanarIK()
    if a.source == "stereo":
        from stereo_hands import StereoArmMapper
        mappers = {arm: StereoArmMapper(ik, scale=a.stereo_scale) for arm in ARMS}
    else:
        mappers = {arm: ArmMapper(ik) for arm in ARMS}
    neutral = clip_pose(NEUTRAL_POSE_RAD)
    cmd = {arm: dict(neutral) for arm in ARMS}
    last_seen = {arm: None for arm in ARMS}
    last_conf = {arm: None for arm in ARMS}
    last_target = {arm: None for arm in ARMS}
    last_offset = {arm: np.zeros(2) for arm in ARMS}
    mode = {arm: "HOLD" for arm in ARMS}
    neutral_mode = a.start_neutral
    phase = "0"
    log = None
    if a.log:
        import csv
        log_f = open(a.log, "w", newline="")
        log = csv.writer(log_f)
        log.writerow(["t", "phase", "arm", "mode", "x", "y", "size", "pitch", "roll", "grip_deg", "conf",
                      "i_pan", "i_reach", "i_height", "i_pitch", "i_roll", "i_grip"]
                     + [f"cmd_{j}" for j in JOINT_NAMES])
    period = 1.0 / PUBLISH_HZ
    t_start = last_loop = last_log = time.monotonic()
    loops = 0
    print(f"publishing {[topic(x, 'joint_command') for x in ARMS]} | keys: q quit, n neutral, c reset; hide a hand and bring it back to re-centre")

    try:
        while rclpy.ok():
            now = time.monotonic()
            dt, last_loop = now - last_loop, now
            frame, hands, _ = src.poll()

            for arm in ARMS:
                if arm in hands:
                    feat, _ = hands[arm]
                    if last_seen[arm] is not None and now - last_seen[arm] > HAND_TIMEOUT_S and not neutral_mode:
                        mappers[arm].reindex()  # hand came back: arm stays, new hand pose = reference
                        print(f"{arm}: hand back - re-centred (arm keeps its position)")
                    last_seen[arm], last_conf[arm] = now, feat.conf
                    last_target[arm], last_offset[arm] = mappers[arm].update(feat, dt, t=now)
                    if log is not None:
                        it = mappers[arm].last
                        log.writerow([f"{now - t_start:.3f}", phase, arm, "NEUTRAL" if neutral_mode else "TRACK",
                                      f"{feat.x:.4f}", f"{feat.y:.4f}", f"{feat.size:.5f}", f"{feat.pitch:.4f}",
                                      f"{feat.roll:.4f}", f"{feat.grip_deg:.1f}", f"{feat.conf:.2f}",
                                      f"{it.pan:.4f}", f"{it.reach:.4f}", f"{it.height:.4f}", f"{it.pitch:.4f}",
                                      f"{it.roll:.4f}", f"{it.grip:.3f}"]
                                     + [f"{last_target[arm][j]:.4f}" for j in JOINT_NAMES])
                age = None if last_seen[arm] is None else now - last_seen[arm]
                if neutral_mode:
                    mode[arm], target = "NEUTRAL", neutral
                elif age is not None and age <= HAND_TIMEOUT_S and last_target[arm] is not None:
                    mode[arm], target = "TRACK", last_target[arm]   # between frames: keep last target
                else:
                    mode[arm], target = "HOLD", cmd[arm]            # hand lost or stream stale
                cmd[arm] = rate_limit(cmd[arm], clip_pose(target), dt)
                node.publish(arm, cmd[arm], status_json(mode[arm], last_conf[arm] if mode[arm] == "TRACK" else None, age))
            rclpy.spin_once(node, timeout_sec=0)
            loops += 1

            if now - last_log > 1.0:
                last_log = now
                parts = []
                for arm in ARMS:
                    deg = " ".join(f"{math.degrees(cmd[arm][j]):+5.0f}" for j in JOINT_NAMES)
                    parts.append(f"{arm} {mode[arm]:7s} [{deg}]")
                subs = {x: node.cmd_pub[x].get_subscription_count() for x in ARMS}
                print(f"{loops / (now - t_start):4.1f}Hz subs={','.join(f'{x}:{c}' for x, c in subs.items())} | "
                      + " | ".join(parts), flush=True)
                if not any(subs.values()) and now - t_start > 3.0:
                    print(f"WARNING: no subscriber. Is mujoco_dual_arm_node.py running with the SAME "
                          f"ROS_DOMAIN_ID ({os.environ.get('ROS_DOMAIN_ID', '0 (unset)')}) in its terminal?", flush=True)

            if frame is not None and not a.headless:
                for arm, (feat, px) in hands.items():
                    if px is None:
                        continue
                    for i, j in CONN:
                        cv2.line(frame, tuple(px[i].astype(int)), tuple(px[j].astype(int)), COLOR[arm], 2)
                    cv2.putText(frame, f"{arm} reach={100 * last_offset[arm][0]:+.0f}cm h={100 * last_offset[arm][1]:+.0f}cm",
                                tuple((px[0] + [-40, 52]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR[arm], 2)
                    miss = f" miss={1000 * feat.miss_m:.0f}mm" if hasattr(feat, "miss_m") else ""
                    cv2.putText(frame, f"{arm} grip={feat.grip_deg:.0f} pitch={math.degrees(feat.pitch):.0f}{miss}", tuple((px[0] + [-40, 30]).astype(int)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR[arm], 2)
                cv2.putText(frame, "NEUTRAL" if neutral_mode else "q quit | n neutral | c reset | hide hand = re-centre",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                if log is not None:
                    cv2.putText(frame, f"LOG phase {phase}: {PHASES.get(phase, '')}", (10, 52),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)
                cv2.imshow("so101 hand teleop (sim)", frame)
            if not a.headless:
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("n"):
                    neutral_mode = not neutral_mode
                    if not neutral_mode:  # arms are at neutral now: hand pose here == neutral
                        for mp_ in mappers.values():
                            mp_.relatch()
                    print("NEUTRAL" if neutral_mode else "neutral released -> tracking")
                if ord("0") <= key <= ord("9"):
                    phase = chr(key)
                    print(f"phase {phase}: {PHASES.get(phase, '')}", flush=True)
                if key == ord("c"):
                    for mp_ in mappers.values():
                        mp_.relatch()
                    print("reset: arms return to neutral, hands re-latched")
            if a.seconds and now - t_start > a.seconds:
                break
            if frame is None:
                time.sleep(max(0.0, period - (time.monotonic() - now)))
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
        if log is not None:
            log_f.close()
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

# SO-101 Vision Teleop: two hands, two arms

Control two SO-101 robot arms with your bare hands. A camera tracks both hands
(MediaPipe). Your **left hand drives arm 1** and your **right hand drives arm 2**. Commands go
over ROS 2 to a MuJoCo simulation of the two arms, and later to the real arms on a Jetson
Orin Nano.

> **Status: work in progress.** Block 1 (vision → ROS 2 → MuJoCo, simulation only) is
> working. Real-arm control is not enabled yet. See [Progress](#progress).

![Dual SO-101 sort task in MuJoCo](docs/img/sim_sort.png)

## Pipeline

```
laptop camera ─┐
               ├─► hand tracking ─► ArmIntent (pan, reach, height, pitch, roll, grip)
phone camera ──┘    (MediaPipe)        │
   (stereo)                            ▼
                               IK ─► /so101/arm{1,2}/joint_command  (ROS 2, radians)
                                         │
                       ┌─────────────────┴──────────────────┐
                       ▼                                    ▼
              MuJoCo dual-arm sim                  Jetson follower node
              (+ web view, sort task)              (real SO-101, not yet enabled)
```

## Progress

| Block | What | Status |
|---|---|---|
| 1a | Command schema for two arms (units, joint limits, TRACK / HOLD / NEUTRAL modes) | ✅ Done |
| 1b | Single-camera hand → arm mapping (relative control, re-centring, IK, 1€ filtering) | ✅ Done, 25/25 offline checks pass |
| 1c | MuJoCo dual-arm sim node + headless web view | ✅ Done |
| 1d | Colour-sorting task + scripted "virtual hand" through the same 6 controls | ✅ Done, 4/4 cubes sorted |
| 1e | Stereo (laptop + phone) 3D hand tracking, calibration | 🔄 In progress |
| 2 | Jetson follower node for the real arms (dry-run, speed limits, safe park) | 🔄 Written, not yet approved for live use |
| 3 | Bimanual teleop on real hardware + data collection with LeRobot | ⏳ Planned |

_Last updated: 2026-12-11_

## Repository layout

| Path | Contents |
|---|---|
| `block1_bridge/schema.py` | Topic names, joint order, limits (rad), neutral pose, modes |
| `block1_bridge/hand_mapping.py` | Hand features → ArmIntent → joint targets (IK) |
| `block1_bridge/hand_teleop_node.py` | ROS 2 publisher: camera / stereo / synthetic hand source |
| `block1_bridge/stereo_hands.py` | Two calibrated cameras → 3D hand → ArmIntent |
| `block1_bridge/mujoco_dual_arm_node.py` | ROS 2 subscriber → MuJoCo dual SO-101 (sim only) |
| `block1_bridge/dual_scene.py`, `sort_task.py` | Two-arm scene and colour-sorting task |
| `block1_bridge/sort_planner.py`, `sort_demo_node.py` | Scripted sort through the hand's control space |
| `block1_bridge/web_view.py`, `mjpeg_capture.py` | Browser view of sim vs real; low-latency MJPEG reader |
| `block1_bridge/so101_follower_node.py`, `follower_ctl.sh` | Jetson node for one real arm (safety-limited) |
| `block1_bridge/test_bridge.py`, `analyze_log.py` | Offline checks; teleop log analysis |
| `SO101/` | SO-101 URDF / MJCF model and meshes |
| `configs/stereo_depth_calib.yaml` | Stereo calibration parameters |
| `docs/` | Project page (GitHub Pages) |

## Quick start (simulation only)

Requirements: Ubuntu with ROS 2 Jazzy, Python 3.12, `mujoco`, `opencv-python`, `mediapipe`,
`numpy`. The stereo source also needs
[SO101_Human_Teleop](https://github.com/henrynitzberg/SO101_Human_Teleop) cloned next to
`block1_bridge/`, plus the MediaPipe `hand_landmarker.task` model.

```bash
# offline checks: no camera, no ROS, no robot
python block1_bridge/test_bridge.py

# scripted sort, in-process physics
python block1_bridge/sort_demo_node.py --offline

# terminal 1: simulator
source block1_bridge/env.sh
python block1_bridge/mujoco_dual_arm_node.py            # or: --headless --stream 8090

# terminal 2: hand tracking from the laptop camera
source block1_bridge/env.sh
python block1_bridge/hand_teleop_node.py --cam 0
```

Keys in the camera window: `q` quit, `n` toggle NEUTRAL, `c` reset to neutral and re-latch.

## Credits

- [LeRobot](https://github.com/huggingface/lerobot) (Hugging Face): SO-101 motor drivers
- [SO101_Human_Teleop](https://github.com/henrynitzberg/SO101_Human_Teleop): stereo calibration and camera utilities
- SO-101 model files from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)
- [MediaPipe Hands](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)

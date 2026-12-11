"""ROS 2 node: /so101/arm{1,2}/joint_command -> MuJoCo dual SO-101 (SO101/so101_new_calib.xml).

Simulation only: never opens a serial port. Each arm starts at NEUTRAL_POSE_RAD and keeps
its last valid command if commands stop (warns after COMMAND_TIMEOUT_S). Incoming
positions are validated (names, finite) and clipped to the XML ctrlrange again here.

  python block1_bridge/mujoco_dual_arm_node.py                 # interactive viewer
  python block1_bridge/mujoco_dual_arm_node.py --headless --seconds 10 --snapshot out.png
  python block1_bridge/mujoco_dual_arm_node.py --headless --stream 8090   # view at http://localhost:8090/
With --stream, the page also shows the REAL arm(s) from /so101/armN/joint_state.
"""
import argparse
import json
import os
import math
import sys
import threading
import time
from pathlib import Path

if "--headless" in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")  # offscreen rendering without a display
import mujoco
import mujoco.viewer
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dual_scene import actuator_ids, build_model  # noqa: E402
from sort_task import score as sort_score
from schema import ARMS, COMMAND_TIMEOUT_S, JOINT_NAMES, NEUTRAL_POSE_RAD, clip_pose, topic  # noqa: E402


class DualArmSim(Node):
    """ROS callbacks run in a background executor thread and only STORE the newest command
    per arm; the sim loop applies it every step. The sim loop's speed (viewer rendering) can
    therefore never back up the message queues."""

    def __init__(self, model, data):
        super().__init__("so101_mujoco_dual_arm")
        self.m, self.d = model, data
        self.act = {a: actuator_ids(model, a, JOINT_NAMES) for a in ARMS}
        self.lock = threading.Lock()
        self.latest = {a: None for a in ARMS}       # newest validated pose, set by callbacks
        self.last_cmd_t = {a: None for a in ARMS}
        self.status = {a: "no status" for a in ARMS}
        self.rx = {a: 0 for a in ARMS}
        self.rejected = {a: 0 for a in ARMS}
        self.timed_out = {a: False for a in ARMS}
        self.apply_pose("arm1", NEUTRAL_POSE_RAD, init_qpos=True)
        self.apply_pose("arm2", NEUTRAL_POSE_RAD, init_qpos=True)
        for a in ARMS:
            self.create_subscription(JointState, topic(a, "joint_command"), lambda msg, a=a: self.on_cmd(a, msg), 10)
            self.create_subscription(String, topic(a, "status"), lambda msg, a=a: self.on_status(a, msg), 10)
            self.create_subscription(JointState, topic(a, "joint_state"), lambda msg, a=a: self.on_real(a, msg), 10)
        self.real = {a: None for a in ARMS}      # measured pose of the real arm, if any
        self.real_t = {a: None for a in ARMS}

    def on_real(self, arm, msg):
        pose = dict(zip(msg.name, msg.position))
        if set(pose) == set(JOINT_NAMES) and all(math.isfinite(v) for v in pose.values()):
            with self.lock:
                self.real[arm], self.real_t[arm] = pose, time.monotonic()

    def real_qpos(self, max_age=1.0):
        """{qpos address: angle} for every arm with fresh real joint_state."""
        now, out = time.monotonic(), {}
        with self.lock:
            for a in ARMS:
                if self.real[a] is not None and now - self.real_t[a] < max_age:
                    for j, i in zip(JOINT_NAMES, self.act[a]):
                        out[self.m.jnt_qposadr[self.m.actuator_trnid[i, 0]]] = self.real[a][j]
        return out

    # --- executor thread -------------------------------------------------------------
    def on_cmd(self, arm, msg):
        pose = dict(zip(msg.name, msg.position))
        if set(pose) != set(JOINT_NAMES) or not all(math.isfinite(v) for v in pose.values()):
            self.rejected[arm] += 1
            return
        with self.lock:
            self.latest[arm] = clip_pose(pose)
            self.last_cmd_t[arm] = time.monotonic()
            self.rx[arm] += 1

    def on_status(self, arm, msg):
        try:
            mode = json.loads(msg.data).get("mode", "?")
        except json.JSONDecodeError:
            mode = "bad status"
        with self.lock:
            self.status[arm] = mode

    # --- sim thread --------------------------------------------------------------------
    def apply_pose(self, arm, pose, init_qpos=False):
        pose = clip_pose(pose)
        for j, i in zip(JOINT_NAMES, self.act[arm]):
            self.d.ctrl[i] = pose[j]
            if init_qpos:
                self.d.qpos[self.m.jnt_qposadr[self.m.actuator_trnid[i, 0]]] = pose[j]

    def apply_latest(self):
        with self.lock:
            latest = {a: self.latest[a] for a in ARMS}
            self.latest = {a: None for a in ARMS}
        for a, pose in latest.items():
            if pose is not None:
                self.apply_pose(a, pose)

    def watchdog(self):
        now = time.monotonic()
        with self.lock:
            last = dict(self.last_cmd_t)
        for a in ARMS:
            t = last[a]
            if t is not None and now - t > COMMAND_TIMEOUT_S and not self.timed_out[a]:
                self.timed_out[a] = True
                with self.lock:
                    self.status[a] = "STALE"
                self.get_logger().warn(f"{a}: no command for {COMMAND_TIMEOUT_S}s - holding last ctrl")
            elif t is not None and now - t <= COMMAND_TIMEOUT_S and self.timed_out[a]:
                self.timed_out[a] = False
                self.get_logger().info(f"{a}: commands resumed")


def set_camera(cam, task=None):
    # Behind the robots, looking along +x. Sides are swapped: arm1 (left hand) is on the screen's RIGHT.
    cam.lookat[:] = [0.15, 0.0, 0.12]
    cam.distance, cam.azimuth, cam.elevation = 1.0, 0.0, -25.0
    if task == "sort":
        cam.lookat[:] = [0.15, 0.0, 0.03]
        cam.distance, cam.elevation = 0.85, -45.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--headless", action="store_true")
    p.add_argument("--seconds", type=float, default=0)
    p.add_argument("--snapshot", type=str, default="", help="Headless: write a PNG of the final state.")
    p.add_argument("--stream", type=int, default=0, metavar="PORT",
                   help="Serve a browser view (sim | real arm) at http://localhost:PORT/")
    p.add_argument("--stream-host", default="127.0.0.1",
                   help="0.0.0.0 to allow other devices on your network to open the view")
    p.add_argument("--task", choices=("none", "sort"), default="none",
                   help="sort: add red/blue cubes and bins (see sort_task.py) and print the score.")
    a = p.parse_args()

    task = None if a.task == "none" else a.task
    model = build_model(task=task)
    data = mujoco.MjData(model)
    rclpy.init()
    node = DualArmSim(model, data)
    mujoco.mj_forward(model, data)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    def spin():
        try:
            executor.spin()
        except Exception:  # context shut down from the main thread: normal exit
            pass

    spin_thread = threading.Thread(target=spin, daemon=True)
    spin_thread.start()
    dom = os.environ.get("ROS_DOMAIN_ID", "0 (unset)")
    print(f"listening on {[topic(x, 'joint_command') for x in ARMS]} | ROS_DOMAIN_ID={dom} "
          f"| discovery={os.environ.get('ROS_AUTOMATIC_DISCOVERY_RANGE', 'default')}", flush=True)

    viewer = None
    if not a.headless:
        viewer = mujoco.viewer.launch_passive(model, data)
        set_camera(viewer.cam, task)

    web = None
    if a.stream:
        from web_view import WebView
        web = WebView(model, lambda c: set_camera(c, task), host=a.stream_host, port=a.stream)
        print(f"browser view: {web.url}", flush=True)
    last_score = None
    t0 = last_log = time.monotonic()
    sim_t0 = data.time
    try:
        while rclpy.ok() and (viewer is None or viewer.is_running()):
            node.apply_latest()
            # advance physics to wall-clock time (real-time), at most 20 ms per iteration
            target = sim_t0 + (time.monotonic() - t0)
            n = 0
            while data.time < target and n < 10:
                mujoco.mj_step(model, data)
                n += 1
            if data.time < target - 0.1:  # fell behind: drop the backlog instead of spiralling
                sim_t0 += target - data.time
            node.watchdog()
            if viewer is not None:
                viewer.sync()
            if web is not None:
                lines = []
                for arm in ARMS:
                    q = [math.degrees(data.qpos[model.jnt_qposadr[model.actuator_trnid[i, 0]]]) for i in node.act[arm]]
                    lines.append(f"{arm} sim {node.status[arm]:7s} [{' '.join(f'{v:+4.0f}' for v in q)}]")
                    rq = node.real[arm]
                    if rq is not None:
                        lines.append(f"{arm} real          [{' '.join(f'{math.degrees(rq[j]):+4.0f}' for j in JOINT_NAMES)}]")
                web.maybe_render(data, node.real_qpos(), lines)
            now = time.monotonic()
            if now - last_log > 1.0:
                last_log = now
                parts = []
                if now - t0 > 3.0 and not any(node.rx.values()):
                    print(f"WARNING: no commands received yet. Is hand_teleop_node.py running with the SAME "
                          f"ROS_DOMAIN_ID ({dom}) and ROS_AUTOMATIC_DISCOVERY_RANGE in its terminal?", flush=True)
                for arm in ARMS:
                    q = [math.degrees(data.qpos[model.jnt_qposadr[model.actuator_trnid[i, 0]]]) for i in node.act[arm]]
                    parts.append(f"{arm} {node.status[arm]:7s} rx={node.rx[arm]:5d} rej={node.rejected[arm]} "
                                 f"q=[{' '.join(f'{v:+5.0f}' for v in q)}]")
                print(" | ".join(parts), flush=True)
                if task == "sort":
                    where, correct = sort_score(model, data)
                    if (correct, where) != last_score:
                        last_score = (correct, where)
                        placed = ", ".join(f"{c.split('/')[0]} {c.split('cube_')[1]}->{b.split('bin_')[1] if b else '-'}"
                                           for c, b in where.items())
                        print(f"SORT SCORE {correct}/{len(where)} | {placed}", flush=True)
            if a.seconds and now - t0 > a.seconds:
                break
            time.sleep(0.002)
    except KeyboardInterrupt:
        pass
    finally:
        if a.snapshot:
            r = mujoco.Renderer(model, 480, 640)
            cam = mujoco.MjvCamera()
            set_camera(cam, task)
            r.update_scene(data, cam)
            import cv2
            cv2.imwrite(a.snapshot, r.render()[:, :, ::-1])
            print(f"wrote {a.snapshot}")
        # Shut the context down first: that wakes executor.spin() in the other thread.
        # (Calling executor.shutdown() while it spins elsewhere can deadlock in rclpy.)
        rclpy.try_shutdown()
        spin_thread.join(timeout=2.0)
        if viewer is not None:
            # mujoco.viewer's close()/atexit glfw.terminate() races the viewer's render
            # thread on this desktop (hang or segfault). ROS is already shut down cleanly,
            # so leave without running that teardown.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)


if __name__ == "__main__":
    main()

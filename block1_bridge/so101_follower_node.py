"""ROS 2 node (runs on the Jetson): /so101/<arm>/joint_command -> one real SO-101 arm.

Same command schema as the MuJoCo sim (schema.py: radians, 6 joints). Conversion to lerobot
(use_degrees=True): joints in degrees; gripper -10..100 deg (closed..open) -> 0..100 %.

Safety:
  - Goal_Position is set to the present position BEFORE torque is enabled, so a stale goal
    left in the motors by another script cannot make the arm jump.
  - Every target is clipped to JOINT_LIMITS_RAD (the MuJoCo ctrlrange) and approached at
    no more than --max-speed deg/s (default 30). lerobot's max_relative_target caps each
    write at --max-step deg from the present position as a second layer.
  - Commands older than COMMAND_TIMEOUT_S -> hold the current goal.
  - Ctrl-C / SIGTERM: drive slowly back to the pose the arm had at startup (park), then
    disable torque. A crash leaves torque ON holding the last goal (the arm does not drop).
  - --dry-run: never enables torque or writes goals; prints what it would send.
  - --test-move JOINT:DEG: ignore ROS, move one joint by DEG and back, then park.

  python block1_bridge/so101_follower_node.py --dry-run
  python block1_bridge/so101_follower_node.py --test-move shoulder_pan:10
  python block1_bridge/so101_follower_node.py
"""
import argparse
import json
import math
import signal
import sys
import threading
import time
from pathlib import Path

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState
from std_msgs.msg import String

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schema import COMMAND_TIMEOUT_S, JOINT_LIMITS_RAD, JOINT_NAMES, topic  # noqa: E402

GRIP_SIM_CLOSED_DEG, GRIP_SIM_OPEN_DEG = math.degrees(JOINT_LIMITS_RAD["gripper"][0]), math.degrees(JOINT_LIMITS_RAD["gripper"][1])


def sim_rad_to_hw(name, rad):
    """Schema radians -> lerobot units (deg, or 0..100 % for the gripper)."""
    if name == "gripper":
        return 100.0 * (math.degrees(rad) - GRIP_SIM_CLOSED_DEG) / (GRIP_SIM_OPEN_DEG - GRIP_SIM_CLOSED_DEG)
    return math.degrees(rad)


def hw_to_sim_rad(name, v):
    if name == "gripper":
        return math.radians(GRIP_SIM_CLOSED_DEG + v / 100.0 * (GRIP_SIM_OPEN_DEG - GRIP_SIM_CLOSED_DEG))
    return math.radians(v)


HW_LIMITS = {j: (sim_rad_to_hw(j, lo), sim_rad_to_hw(j, hi)) for j, (lo, hi) in JOINT_LIMITS_RAD.items()}


def clip_hw(goal):
    return {j: min(HW_LIMITS[j][1], max(HW_LIMITS[j][0], float(goal[j]))) for j in JOINT_NAMES}


def step_toward(cur, target, max_step):
    return {j: cur[j] + max(-max_step, min(max_step, target[j] - cur[j])) for j in JOINT_NAMES}


class Arm:
    """Thin wrapper over lerobot's SO101Follower with a safe connect/park sequence."""

    def __init__(self, port, calib_dir, calib_id, max_step, dry_run):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        cfg = SO101FollowerConfig(port=port, id=calib_id, calibration_dir=Path(calib_dir).expanduser(),
                                  max_relative_target=max_step, use_degrees=True,
                                  disable_torque_on_disconnect=True)
        self.robot = SO101Follower(cfg)
        self.dry_run = dry_run

    def connect(self):
        r = self.robot
        r.bus.connect()
        if not r.is_calibrated:
            raise SystemExit("Calibration file does not match the motors - refusing to move. Check --calib-id.")
        if self.dry_run:
            return self.read()
        bus = r.bus
        with bus.torque_disabled():  # torque is re-enabled when this block exits
            bus.configure_motors()
            for m in bus.motors:
                bus.set_operating_mode("position", m)
                bus.write("P_Coefficient", m, r.config.position_p_coefficient)
                bus.write("I_Coefficient", m, r.config.position_i_coefficient)
                bus.write("D_Coefficient", m, r.config.position_d_coefficient)
                if m == "gripper":
                    bus.write("Max_Torque_Limit", m, 500)
                    bus.write("Protection_Current", m, 250)
                    bus.write("Overload_Torque", m, 25)
            present_raw = bus.sync_read("Present_Position", normalize=False)
            bus.sync_write("Goal_Position", present_raw, normalize=False)  # no jump on torque-on
        return self.read()

    def read(self):
        return dict(self.robot.bus.sync_read("Present_Position", num_retry=2))

    def send(self, goal):
        if self.dry_run:
            return goal
        sent = self.robot.send_action({f"{j}.pos": goal[j] for j in JOINT_NAMES})
        return {k.removesuffix(".pos"): v for k, v in sent.items()}

    def disconnect(self, disable_torque=True):
        if self.dry_run:
            self.robot.bus.disconnect(disable_torque=False)
        else:
            self.robot.bus.disconnect(disable_torque=disable_torque)


class FollowerNode(Node):
    def __init__(self, arm_name):
        super().__init__(f"so101_follower_{arm_name}")
        self.arm_name = arm_name
        self.lock = threading.Lock()
        self.latest, self.latest_t, self.rx, self.rejected = None, None, 0, 0
        self.create_subscription(JointState, topic(arm_name, "joint_command"), self.on_cmd, 10)
        self.state_pub = self.create_publisher(JointState, topic(arm_name, "joint_state"), 10)
        self.status_pub = self.create_publisher(String, topic(arm_name, "hw_status"), 10)

    def on_cmd(self, msg):
        pose = dict(zip(msg.name, msg.position))
        if set(pose) != set(JOINT_NAMES) or not all(math.isfinite(v) for v in pose.values()):
            self.rejected += 1
            return
        with self.lock:
            self.latest = clip_hw({j: sim_rad_to_hw(j, pose[j]) for j in JOINT_NAMES})
            self.latest_t = time.monotonic()
            self.rx += 1

    def take(self):
        with self.lock:
            return self.latest, self.latest_t

    def publish_state(self, present, mode):
        m = JointState()
        m.header.stamp = self.get_clock().now().to_msg()
        m.name = list(JOINT_NAMES)
        m.position = [hw_to_sim_rad(j, present[j]) for j in JOINT_NAMES]
        self.state_pub.publish(m)
        self.status_pub.publish(String(data=json.dumps({"mode": mode, "rx": self.rx})))


def fmt(d):
    return " ".join(f"{j[:5]}={d[j]:+7.1f}" for j in JOINT_NAMES)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", default="arm1", choices=("arm1", "arm2"))
    p.add_argument("--port", default="/dev/ttyACM0")
    p.add_argument("--calib-dir", default="~/Projects/lerobot/arm_calibration")
    p.add_argument("--calib-id", default="arm_1_calibration",
                   help="lerobot loads <calib-dir>/<calib-id>.json")
    p.add_argument("--max-speed", type=float, default=30.0, help="deg/s (gripper: %%/s) cap on goal motion")
    p.add_argument("--max-step", type=float, default=8.0, help="lerobot max_relative_target, deg per write")
    p.add_argument("--rate", type=float, default=30.0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--test-move", default="", help="JOINT:DEG, e.g. shoulder_pan:10")
    p.add_argument("--seconds", type=float, default=0)
    a = p.parse_args()

    arm = Arm(a.port, a.calib_dir, a.calib_id, a.max_step, a.dry_run)
    start = arm.connect()
    print(f"connected {a.arm} on {a.port} ({a.calib_id}) {'DRY RUN - torque off' if a.dry_run else 'TORQUE ON, holding'}")
    print(f"start pose: {fmt(start)}  (park pose)")

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # Ctrl-C must reach our park code
    node = FollowerNode(a.arm)
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    def spin():
        try:
            ex.spin()
        except Exception:  # context shut down at exit: normal
            pass

    threading.Thread(target=spin, daemon=True).start()

    test = None
    if a.test_move:
        j, d = a.test_move.split(":")
        if j not in JOINT_NAMES:
            raise SystemExit(f"unknown joint {j}")
        tgt = dict(start)
        tgt[j] = start[j] + float(d)
        test = [clip_hw(tgt), dict(start)]
        print(f"TEST MOVE: {j} {start[j]:+.1f} -> {test[0][j]:+.1f} -> back, at {a.max_speed} deg/s")

    goal = dict(start)          # current commanded goal (starts at the present pose)
    period = 1.0 / a.rate
    t0 = last_log = time.monotonic()
    mode = "HOLD"
    try:
        while not stop.is_set():
            now = time.monotonic()
            if test is not None:
                target = test[0]
                if all(abs(goal[j] - target[j]) < 0.05 for j in JOINT_NAMES):
                    test.pop(0)
                    if not test:
                        print("test move done")
                        break
                    target = test[0]
                mode = "TEST"
            else:
                cmd, cmd_t = node.take()
                if cmd is not None and now - cmd_t < COMMAND_TIMEOUT_S:
                    target, mode = cmd, "TRACK"
                else:
                    target, mode = goal, "HOLD"
            goal = step_toward(goal, target, a.max_speed * period)
            sent = arm.send(goal)
            present = arm.read()
            node.publish_state(present, mode)
            if now - last_log > 1.0:
                last_log = now
                print(f"{mode:5s} rx={node.rx:5d} | goal {fmt(goal)}\n      present        {fmt(present)}", flush=True)
            if a.seconds and now - t0 > a.seconds:
                break
            time.sleep(max(0.0, period - (time.monotonic() - now)))
    except KeyboardInterrupt:
        pass
    except Exception as e:  # leave torque ON holding the last goal rather than dropping the arm
        print(f"ERROR {e!r} - leaving torque on, holding last goal")
        rclpy.try_shutdown()
        raise
    # park: back to the start pose, slowly, then torque off
    if not a.dry_run:
        print("parking: returning to start pose, then torque off ...")
        t_end = time.monotonic() + 15.0
        while time.monotonic() < t_end and any(abs(goal[j] - start[j]) > 0.05 for j in JOINT_NAMES):
            goal = step_toward(goal, start, a.max_speed * period)
            arm.send(goal)
            time.sleep(period)
        time.sleep(0.8)
    arm.disconnect(disable_torque=True)
    print("disconnected" + ("" if a.dry_run else ", torque off"))
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()

"""Scripted sort through the hand's control space.

Plans top-down grasps for both arms, turns every waypoint into an ArmIntent (pan, reach,
height, pitch, roll, grip: the same 6 values a tracked hand produces) and plays them back.

  ROS (sim must run with --task sort):
    python block1_bridge/sort_demo_node.py
  No ROS, in-process physics, prints the score:
    python block1_bridge/sort_demo_node.py --offline
"""
import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hand_mapping import ArmMapper, PlanarIK  # noqa: E402
from schema import ARMS, JOINT_NAMES, NEUTRAL_POSE_RAD, PUBLISH_HZ, clip_pose, rate_limit, status_json  # noqa: E402
from sort_planner import IntentPlayer, TopDownSolver, plan_arm  # noqa: E402


def make_players():
    ik, solver = PlanarIK(), TopDownSolver()
    mappers = {a: ArmMapper(ik) for a in ARMS}
    players = {}
    for a in ARMS:
        steps, worst = plan_arm(mappers[a], solver)
        players[a] = IntentPlayer(steps)
        print(f"{a}: {len(steps)} waypoints, {sum(t for t, _ in steps):.1f}s, worst IK error {worst * 1000:.2f} mm")
    return mappers, players


def run_offline():
    import mujoco
    from dual_scene import actuator_ids, build_model
    from sort_task import score

    m = build_model(task="sort")
    d = mujoco.MjData(m)
    ids = {a: actuator_ids(m, a, JOINT_NAMES) for a in ARMS}
    for a in ARMS:
        for j, i in zip(JOINT_NAMES, ids[a]):
            d.ctrl[i] = NEUTRAL_POSE_RAD[j]
            d.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]] = NEUTRAL_POSE_RAD[j]
    mappers, players = make_players()
    cmd = {a: clip_pose(NEUTRAL_POSE_RAD) for a in ARMS}
    dt = 1.0 / PUBLISH_HZ
    for _ in range(int(40 / dt)):
        for a in ARMS:
            pose, _ = mappers[a].intent_to_pose(players[a].step(dt))
            cmd[a] = rate_limit(cmd[a], pose, dt)
            for j, i in zip(JOINT_NAMES, ids[a]):
                d.ctrl[i] = cmd[a][j]
        for _ in range(int(round(dt / m.opt.timestep))):
            mujoco.mj_step(m, d)
        if all(p.done() for p in players.values()):
            break
    for _ in range(500):
        mujoco.mj_step(m, d)
    where, correct = score(m, d)
    print(f"SORT SCORE {correct}/{len(where)}", where)
    return correct == len(where)


def run_ros(loops):
    import rclpy
    from hand_teleop_node import HandTeleopNode

    rclpy.init()
    node = HandTeleopNode()
    t_wait = time.monotonic()
    while min(node.cmd_pub[a].get_subscription_count() for a in ARMS) == 0:
        if time.monotonic() - t_wait > 10:
            print("WARNING: no subscriber after 10 s - is mujoco_dual_arm_node.py --task sort running "
                  "with the same ROS_DOMAIN_ID?")
            t_wait = time.monotonic()
        rclpy.spin_once(node, timeout_sec=0.1)
    print("sim found, starting sort")
    try:
        for k in range(loops):
            mappers, players = make_players()
            cmd = {a: clip_pose(NEUTRAL_POSE_RAD) for a in ARMS}
            period, last = 1.0 / PUBLISH_HZ, time.monotonic()
            while not all(p.done() for p in players.values()) and rclpy.ok():
                now = time.monotonic()
                dt, last = now - last, now
                for a in ARMS:
                    pose, _ = mappers[a].intent_to_pose(players[a].step(dt))
                    cmd[a] = rate_limit(cmd[a], pose, dt)
                    node.publish(a, cmd[a], status_json("TRACK", 1.0, 0.0))
                rclpy.spin_once(node, timeout_sec=0)
                time.sleep(max(0.0, period - (time.monotonic() - now)))
            print(f"run {k + 1}/{loops} finished")
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--offline", action="store_true")
    p.add_argument("--loops", type=int, default=1)
    a = p.parse_args()
    if a.offline:
        sys.exit(0 if run_offline() else 1)
    run_ros(a.loops)

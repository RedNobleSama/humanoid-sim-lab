"""ROS 2 Jazzy 仿真节点。订阅 /odom，按墙钟向 /cmd_vel 发布前进或站定命令。"""

import argparse
import json
import os
import time

import rclpy
from distance import PERIOD, DistanceGoal, feedback
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distance", type=float, default=2)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--expect-robot")
    args = parser.parse_args()
    profile = json.loads(os.environ["HUMANOID_PROFILE"])
    if args.expect_robot and args.expect_robot != profile["key"]:
        parser.error(
            f"当前 ROS 2 实验台运行 {profile['key']}，与请求的 {args.expect_robot} 不符。未发送指令。"
        )
    rclpy.init(args=[])
    node = rclpy.create_node(profile["key"] + "_distance_goal")
    pub = node.create_publisher(Twist, "/cmd_vel", 1)
    goal = DistanceGoal(args.distance, time.monotonic(), **profile["goal"])

    def on_odom(msg):
        if msg.header.frame_id != "odom" or msg.child_frame_id != profile["base"]:
            goal.finish("frame_mismatch")
            return
        t = msg.header.stamp
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        try:
            sample = feedback(
                t.sec + t.nanosec * 1e-9, (p.x, p.y, p.z), (q.w, q.x, q.y, q.z), (v.x, v.y, v.z)
            )
        except ValueError:
            goal.finish("invalid")
            return
        goal.observe(sample, time.monotonic())

    node.create_subscription(Odometry, "/odom", on_odom, 1)
    next_pub = 0
    last_phase = None
    finished_at = None
    try:
        while rclpy.ok():
            # 即使没有任何回调也定期运行。用墙钟检测反馈丢失和仿真暂停。
            rclpy.spin_once(node, timeout_sec=0.008)
            now = time.monotonic()
            if now < next_pub:
                continue
            next_pub = now + PERIOD
            msg = Twist()
            if pub.get_subscription_count() or goal.origin:
                msg.linear.x, msg.linear.y, msg.angular.z = goal.command(now)
            elif now - goal.started > 6:
                goal.finish("no_bridge")
            pub.publish(msg)
            if last_phase != goal.phase:
                if not args.json:
                    print(
                        f"{goal.phase}   前进 {goal.forward:.3f} m   侧移 {goal.lateral:+.3f} m",
                        flush=True,
                    )
                last_phase = goal.phase
            if goal.done:
                finished_at = finished_at or now
                # 多发几次显式零指令。反馈中断时继续留出一段时间观察是否会重新起步。
                if now - finished_at >= (1.2 if goal.phase == "stale" else 0.16):
                    break
    finally:
        if rclpy.ok():
            pub.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()
    if args.json:
        print(json.dumps(goal.result(), allow_nan=False))
    else:
        print(f"终点平面误差 {goal.error * 100:.2f} cm   结果 {goal.phase}")
        if goal.phase != "reached":
            raise SystemExit(1)


if __name__ == "__main__":
    main()

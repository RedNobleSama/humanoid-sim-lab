"""Independent ROS 2 client. Verify both directions, including the command timeout."""

import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState
from tf2_msgs.msg import TFMessage


def main():
    rclpy.init()
    node = rclpy.create_node("g1_check")
    pub = node.create_publisher(Twist, "/cmd_vel", 1)
    seen = {}
    topics = {
        "/clock": Clock,
        "/odom": Odometry,
        "/imu/data": Imu,
        "/joint_states": JointState,
        "/tf": TFMessage,
    }
    for name, msg_type in topics.items():
        node.create_subscription(msg_type, name, lambda x, key=name: seen.update({key: x}), 1)

    def spin_until(condition, timeout=12, send=None):
        deadline = time.monotonic() + timeout
        next_pub = 0.0
        while not condition():
            now = time.monotonic()
            if now > deadline:
                raise TimeoutError(f"ROS 2 超时，已收到 {list(seen)}")
            if send is not None and now >= next_pub:
                pub.publish(send)
                next_pub = now + 0.08
            rclpy.spin_once(node, timeout_sec=0.03)

    def stamp():
        clock = seen["/clock"].clock
        return clock.sec + clock.nanosec * 1e-9

    try:
        spin_until(lambda: len(seen) == len(topics) and pub.get_subscription_count() > 0)
        assert len(seen["/joint_states"].position) == 29
        assert "left_knee_joint" in seen["/joint_states"].name
        assert seen["/tf"].transforms[0].child_frame_id == "pelvis"
        assert math.isfinite(seen["/imu/data"].linear_acceleration.z)
        t0, x0 = stamp(), seen["/odom"].pose.pose.position.x
        msg = Twist()
        msg.linear.x = 0.5
        spin_until(lambda: stamp() - t0 >= 2, send=msg)
        dx = seen["/odom"].pose.pose.position.x - x0
        assert 0.45 < dx < 1.4, f"/cmd_vel 未产生预期位移，dx={dx:.3f}"
        spin_until(lambda: stamp() - t0 >= 3.7)
        v = seen["/odom"].twist.twist.linear.x
        assert abs(v) < 0.12, f"指令失效后未停稳，v={v:.3f}"
        print(
            f"ROS 2 ✓ 29 轴、IMU、时钟、TF 和里程计已收到。2 秒前移 {dx:.3f} m，超时后 {v:.3f} m/s"
        )
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

"""Independent ROS 2 client. Verify both directions, including the command timeout."""

import json
import math
import os
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState
from tf2_msgs.msg import TFMessage


def main():
    rclpy.init()
    profile = json.loads(os.environ["HUMANOID_PROFILE"])
    axes = profile["axes"]
    node = rclpy.create_node(profile["key"] + "_check")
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

    def synchronized():
        if len(seen) != len(topics) or not seen["/tf"].transforms:
            return False
        clock = seen["/clock"].clock
        return seen["/tf"].transforms[0].header.stamp == clock and all(
            seen[key].header.stamp == clock for key in ["/joint_states", "/odom", "/imu/data"]
        )

    def validate():
        joints = seen["/joint_states"]
        assert len(set(joints.name)) == len(joints.name) == axes
        assert set(profile["knees"]).issubset(joints.name)
        for values in [joints.position, joints.velocity, joints.effort]:
            assert len(values) == axes and all(map(math.isfinite, values))
        assert any(abs(v) > 0.1 for v in joints.effort), "没有读到实际关节力矩"
        odom, imu, tf = seen["/odom"], seen["/imu/data"], seen["/tf"].transforms[0]
        assert tf.header.frame_id == odom.header.frame_id == "odom"
        assert tf.child_frame_id == odom.child_frame_id == imu.header.frame_id == profile["base"]
        quat = odom.pose.pose.orientation
        assert quat == imu.orientation == tf.transform.rotation
        assert math.isclose(math.hypot(quat.w, quat.x, quat.y, quat.z), 1, abs_tol=1e-6)
        assert imu.angular_velocity == odom.twist.twist.angular
        for axis in ("x", "y", "z"):
            assert getattr(odom.pose.pose.position, axis) == getattr(tf.transform.translation, axis)
            for vector in (
                tf.transform.translation,
                odom.twist.twist.linear,
                imu.linear_acceleration,
                imu.angular_velocity,
            ):
                assert math.isfinite(getattr(vector, axis))

    try:
        spin_until(lambda: synchronized() and pub.get_subscription_count() > 0)
        validate()
        t0, x0 = stamp(), seen["/odom"].pose.pose.position.x
        msg = Twist()
        msg.linear.x = 0.5
        spin_until(lambda: synchronized() and stamp() - t0 >= 2, send=msg)
        validate()
        dx = seen["/odom"].pose.pose.position.x - x0
        assert 0.45 < dx < 1.4, f"/cmd_vel 未产生预期位移，dx={dx:.3f}"
        spin_until(lambda: synchronized() and stamp() - t0 >= 3.7)
        validate()
        v = seen["/odom"].twist.twist.linear.x
        assert abs(v) < 0.12, f"指令失效后未停稳，v={v:.3f}"
        print(
            f"ROS 2 ✓ {axes} 轴、IMU、时钟、TF 和里程计同帧一致。2 秒前移 {dx:.3f} m，超时后 {v:.3f} m/s"
        )
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

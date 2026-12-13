"""Run inside the ROS 2 Jazzy container. No Python packages from the host are loaded."""

import json
import math
import os
import socket
import time

import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState
from tf2_ros import TransformBroadcaster


def put3(field, xyz):
    field.x, field.y, field.z = xyz


class SimulationBridge(Node):
    def __init__(self):
        self.profile = json.loads(os.environ["HUMANOID_PROFILE"])
        super().__init__(self.profile["key"] + "_sim")
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.bind("/bus/state")
        self.sock.setblocking(False)
        self.clk = self.create_publisher(Clock, "/clock", 10)
        self.joints = self.create_publisher(JointState, "/joint_states", 10)
        self.odom = self.create_publisher(Odometry, "/odom", 10)
        self.imu = self.create_publisher(Imu, "/imu/data", 10)
        self.tf_pub = TransformBroadcaster(self)
        self.create_subscription(Twist, "/cmd_vel", self.on_twist, 1)
        self.create_timer(0.005, self.publish_state)
        self.get_logger().info("Local simulation bridge ready")

    def on_twist(self, msg):
        cmd = [msg.linear.x, msg.linear.y, msg.angular.z]
        if not all(math.isfinite(v) for v in cmd):
            self.get_logger().warn("Ignoring non-finite /cmd_vel")
            return
        try:
            # Linux 本机容器和宿主共享单调时钟。暂停期间排队的旧指令也会过期。
            packet = json.dumps([time.monotonic(), cmd]).encode()
            self.sock.sendto(packet, "/bus/command")
        except (BlockingIOError, ConnectionRefusedError, FileNotFoundError):
            pass

    def publish_state(self):
        try:
            data = json.loads(self.sock.recv(16384))
        except BlockingIOError:
            return
        if data.get("robot") != self.profile["key"] or data.get("base") != self.profile["base"]:
            raise ValueError("机型或基座坐标系与 ROS 2 会话不一致")
        sec, ns = divmod(round(data["time"] * 1e9), 10**9)
        stamp = Time(sec=sec, nanosec=ns)
        self.clk.publish(Clock(clock=stamp))

        joints = JointState()
        joints.header.stamp = stamp
        joints.name, joints.position = data["names"], data["q"]
        joints.velocity, joints.effort = data["dq"], data["effort"]
        self.joints.publish(joints)

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = data["base"]
        put3(odom.pose.pose.position, data["position"])
        orientation = odom.pose.pose.orientation
        orientation.w, orientation.x, orientation.y, orientation.z = data["quaternion"]
        put3(odom.twist.twist.linear, data["linear"])
        put3(odom.twist.twist.angular, data["angular"])
        # 故障练习只中断里程计。时钟、关节、惯性与命令通道继续运行。
        if data.get("send_odom", True):
            self.odom.publish(odom)

        tf = TransformStamped()
        tf.header = odom.header
        tf.child_frame_id = odom.child_frame_id
        put3(tf.transform.translation, data["position"])
        tf.transform.rotation = orientation
        self.tf_pub.sendTransform(tf)

        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = data["base"]
        imu.orientation = orientation
        put3(imu.angular_velocity, data["angular"])
        put3(imu.linear_acceleration, data["acceleration"])
        self.imu.publish(imu)


def main():
    rclpy.init()
    node = SimulationBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.sock.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

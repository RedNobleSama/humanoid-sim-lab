"""用私有 Unix 数据报连接本地仿真和容器内的 ROS 2。"""

import argparse
import json
import os
import socket
import subprocess
import tempfile
import time
from pathlib import Path

from robots import DEFAULT, get_robot

from . import backends, trained
from .robot import STOP

ROOT = Path(__file__).resolve().parents[1]
IMAGE = (ROOT / "ros2/image.lock").read_text().strip()
NAME = f"humanoid-sim-jazzy-{os.getuid()}"
TIMEOUT = 0.5


def ros_exec(*args, name=NAME):
    return ["docker", "exec", name, "/ros_entrypoint.sh", *args]


class Bridge:
    def __init__(self, *, check=False, robot=DEFAULT):
        self.spec = get_robot(robot)
        self.name = f"{NAME}-test-{os.getpid()}" if check else NAME
        self.tmp = tempfile.TemporaryDirectory(prefix="humanoid-bus-", dir="/tmp")
        self.bus = Path(self.tmp.name)
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.bind(str(self.bus / "command"))
        self.sock.setblocking(False)
        self.last_cmd = STOP
        self.received = self.changed_at = -float("inf")
        self.container = None

    def __enter__(self):
        profile = {
            "key": self.spec.key,
            "base": self.spec.base,
            "axes": self.spec.axes,
            "knees": self.spec.knees,
            "goal": self.spec.goal,
        }
        args = [
            "docker",
            "run",
            "--detach",
            "--rm",
            "--name",
            self.name,
            "--network",
            "none",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--read-only",
            "--tmpfs",
            "/tmp",
            "-e",
            "HOME=/tmp",
            "-e",
            "HUMANOID_PROFILE=" + json.dumps(profile),
            "-e",
            "ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST",
            "-e",
            "ROS_DOMAIN_ID=42",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-v",
            f"{self.bus}:/bus",
            "-v",
            f"{ROOT / 'ros2'}:/lab:ro",
            IMAGE,
            "python3",
            "-u",
            "/lab/bridge.py",
        ]
        try:
            self.container = subprocess.check_output(args, text=True).strip()
            for _ in range(150):
                if (self.bus / "state").is_socket():
                    return self
                time.sleep(0.1)
            subprocess.run(["docker", "logs", self.container], check=False)
            raise RuntimeError("ROS 2 容器未就绪，请检查 Docker 日志")
        except BaseException:
            self.close()
            raise

    def read(self):
        while True:
            try:
                self.received, cmd = json.loads(self.sock.recv(1024))
                if tuple(cmd) != self.last_cmd:
                    self.changed_at = self.received
                self.last_cmd = tuple(cmd)
            except BlockingIOError:
                break
        return self.last_cmd if time.monotonic() - self.received < TIMEOUT else STOP

    def publish(self, state):
        try:
            self.sock.sendto(json.dumps(state, allow_nan=False).encode(), str(self.bus / "state"))
        except BlockingIOError:
            pass  # 工具暂时来不及处理时丢一帧，物理步不等网络。

    def close(self):
        self.sock.close()
        if self.container:
            subprocess.run(
                ["docker", "stop", "-t", "2", self.container],
                stdout=subprocess.DEVNULL,
                check=False,
            )
        self.tmp.cleanup()

    def __exit__(self, *_):
        self.close()


def check_ros(backend="mujoco", model_file=None, *, robot_key=DEFAULT):
    with (
        backends.simulation(backend, model_file, robot=robot_key) as robot,
        Bridge(check=True, robot=robot_key) as bridge,
    ):
        cmd = ros_exec("python3", "/lab/check.py", name=bridge.name)
        with subprocess.Popen(cmd) as proc:
            tick = time.monotonic()
            timeout = tick + 48
            try:
                while proc.poll() is None:
                    robot.step(bridge.read())
                    bridge.publish(robot.state())
                    tick = max(tick + robot.dt, time.monotonic())
                    time.sleep(max(0, tick - time.monotonic()))
                    if time.monotonic() >= timeout:
                        raise TimeoutError("ROS 2 集成测试超时")
                if proc.returncode:
                    raise RuntimeError("ROS 2 集成测试未通过")
            finally:
                if proc.poll() is None:
                    proc.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="./sim ros-check", description=__doc__, allow_abbrev=False
    )
    backends.options(parser)
    args = parser.parse_args()
    print("ROS 2 接口测试", args.robot, args.backend, flush=True)
    check_ros(args.backend, trained.select(parser, args), robot_key=args.robot)

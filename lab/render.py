"""MuJoCo camera shared by the browser, native viewer and MP4 export."""

import shutil
import subprocess
from contextlib import contextmanager

import mujoco as mj


def aim(camera, robot, azimuth=125, elevation=-12, distance=2.08):
    camera.azimuth = azimuth
    camera.elevation = elevation
    camera.distance = distance
    height = max(0.32, min(0.69, robot.data.qpos[2] * 0.70 + 0.17))
    camera.lookat[:] = [*robot.data.qpos[:2], height]


class PoseDisplay:
    """用当前机型的显示模型绘制另一物理后端的位姿，不调用 MuJoCo 的动力学积分。"""

    def __init__(self, model):
        self.model = model
        self.data = mj.MjData(model)

    def update(self, state):
        self.data.time = state["time"]
        self.data.qpos[:] = [*state["position"], *state["quaternion"], *state["q"]]
        # 渲染器需要世界系几何、灯光和相机位姿。这里计算的位置量不会反馈给物理后端。
        mj.mj_fwdPosition(self.model, self.data)


class Camera:
    def __init__(self, robot, width=960, height=600):
        self.robot = robot
        self.width, self.height = width, height
        # 使用统一的显示补光与远景颜色。此处只改渲染参数，不影响求解器。
        robot.model.vis.headlight.ambient[:] = 0.30
        robot.model.vis.headlight.diffuse[:] = 0.60
        robot.model.vis.rgba.haze[:] = (0.15, 0.25, 0.35, 1)
        robot.model.vis.global_.offwidth = width
        robot.model.vis.global_.offheight = height
        self.cam = mj.MjvCamera()
        mj.mjv_defaultCamera(self.cam)
        self.renderer = mj.Renderer(robot.model, height, width)

    def image(self, **kwargs):
        aim(self.cam, self.robot, **kwargs)
        self.renderer.update_scene(self.robot.data, camera=self.cam)
        return self.renderer.render()

    def close(self):
        self.renderer.close()


@contextmanager
def video(robot, path):
    if not shutil.which("ffmpeg"):
        raise SystemExit("录制 MP4 需要 ffmpeg。可去掉 --video 继续仿真。")
    if path.exists():
        raise FileExistsError(f"{path} 已存在。为保留上次录像，请换一个文件名。")
    path.parent.mkdir(parents=True, exist_ok=True)
    camera = Camera(robot, 1280, 800)
    args = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1280x800",
        "-framerate",
        "25",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    try:
        with subprocess.Popen(args, stdin=subprocess.PIPE) as process:
            try:
                yield lambda: process.stdin.write(camera.image().tobytes())
            finally:
                process.stdin.close()
                if process.wait():
                    raise RuntimeError("FFmpeg 编码失败，请检查输出路径和 libx264 支持")
    finally:
        camera.close()

"""机型元数据和接口。列出机型及准备资源时不导入物理引擎或训练依赖。"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class RobotSpec:
    key: str
    label: str
    port: int
    axes: int
    actions: int
    observations: int
    asset_dir: str
    lock: str
    scene: str
    weights: str
    sources: tuple[str, ...]
    base: str
    gyro: str
    acceleration: str
    floor: str
    knees: tuple[str, str]
    feet: tuple[str, str]
    fall_height: float
    # 只有需要不同于 XML 默认值的机型才指定复位高度。
    initial_height: float | None
    policy: Callable
    backends: tuple[str, ...] = ("mujoco",)
    lab_ports: tuple[int, int] | None = None
    visual_group: int = 1
    mesh_tones: tuple[float, float] | None = None
    model_source: str = ""
    student: bool = False
    accelerometer_site: str | None = None
    limits: tuple = ((-0.5, 1.0), (-0.3, 0.3), (-0.2, 0.2))
    reverse: float = -0.35
    strafe: float = 0.28
    approach: float = 0.30
    brake: float = 0.07

    @property
    def goal(self):
        return {"approach": self.approach, "brake": self.brake, "fall_height": self.fall_height}

    @property
    def assets(self):
        return ROOT / ".local" / self.asset_dir

    @property
    def manifest(self):
        return ROOT / self.lock

    def web_port(self, backend):
        self.validate(backend)
        if backend == "mujoco":
            return self.port
        if self.lab_ports is None:
            raise ValueError("请给独立物理后端指定端口")
        return self.lab_ports[("physx", "newton").index(backend)]

    def validate(self, backend="mujoco", *, student=False):
        if backend not in self.backends:
            raise ValueError(f"{self.label} 尚未接入 {backend}，可选 {', '.join(self.backends)}")
        if student and not self.student:
            raise ValueError(f"{self.label} 仅支持官方策略，不能加载学生策略")

    def check_assets(self, *, model_only=False):
        files = json.loads(self.manifest.read_text())["files"]
        for name, meta in files.items():
            if model_only and meta["source"] != files[self.scene]["source"]:
                continue
            path = self.assets / name
            if (
                not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]
            ):
                raise ValueError(
                    f"{self.label} 的 {name} 缺失或校验失败，请运行 ./sim setup --robot {self.key}"
                )

    def ready(self):
        """从本地校验所有文件，避免展示装到一半或损坏的机型。"""
        try:
            self.check_assets()
        except (ValueError, OSError):
            return False
        return True

    def load_model(self):
        import mujoco as mj

        path = self.assets / self.scene
        if not self.accelerometer_site:
            return mj.MjModel.from_xml_path(str(path))
        # 在原有 IMU 站点增加仿真加速度计。上游 XML 保持原样以便重验摘要。
        spec = mj.MjSpec.from_file(str(path))
        spec.add_sensor(
            name=self.acceleration,
            type=mj.mjtSensor.mjSENS_ACCELEROMETER,
            objtype=mj.mjtObj.mjOBJ_SITE,
            objname=self.accelerometer_site,
        )
        return spec.compile()

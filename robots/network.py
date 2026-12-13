"""用 NumPy 执行两种已知的 ELU 多层感知机，不反序列化 pickle 或运行下载的代码。"""

import hashlib
import io
import json
from itertools import pairwise
from zipfile import ZipFile

import numpy as np


def verified_bytes(spec):
    raw = (spec.assets / spec.weights).read_bytes()
    expected = json.loads(spec.manifest.read_text())["files"][spec.weights]["sha256"]
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"{spec.label} 权重校验失败，请运行 ./sim setup --robot {spec.key}")
    return raw


class WalkNetwork:
    """只适用于锁定的网络结构与张量顺序。更换版本时必须重新逐帧核对。"""

    def __init__(self, spec, inputs, prefix, *, normalize=False):
        self.inputs = inputs
        self.label = spec.label
        self.normalize = normalize
        with ZipFile(io.BytesIO(verified_bytes(spec))) as archive:

            def tensor(key):
                return np.frombuffer(archive.read(f"{prefix}/data/{key}"), dtype="<f4")

            widths = (inputs, 512, 256, 128, spec.actions)
            self.layers = [
                (tensor(2 * i).reshape(out, width), tensor(2 * i + 1).reshape(out))
                for i, (width, out) in enumerate(pairwise(widths))
            ]
            if normalize:
                # T1 的附加张量顺序为均值、方差、标准差、样本数。
                self.mean = tensor(8).reshape(inputs)
                self.scale = tensor(10).reshape(inputs) + np.float32(1e-8)

    def __call__(self, observation):
        x = np.asarray(observation, dtype=np.float32)
        if x.shape != (self.inputs,) or not np.isfinite(x).all():
            raise ValueError(f"{self.label} 需要 {self.inputs} 个有限观测值")
        if self.normalize:
            x = (x - self.mean) / self.scale
        for index, (weight, bias) in enumerate(self.layers):
            x = np.einsum("ij,j->i", weight, x) + bias
            if index < len(self.layers) - 1:
                negative = x < 0
                x[negative] = np.expm1(x[negative])
        return x


class StudentNetwork:
    """独立的 ONNX 推理。T1 学生接收原始 720 维观测，归一化已随模型导出。"""

    def __init__(self, spec, path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        self.inputs = spec.observations
        if (
            len(inputs) != 1
            or len(outputs) != 1
            or inputs[0].name != "obs"
            or outputs[0].name != "actions"
            or inputs[0].type != "tensor(float)"
            or outputs[0].type != "tensor(float)"
            or inputs[0].shape != [1, self.inputs]
            or outputs[0].shape != [1, spec.actions]
        ):
            raise ValueError(
                f"{spec.label} 学生策略需要 {self.inputs} 维观测和 {spec.actions} 维动作"
            )

    def __call__(self, observation):
        x = np.asarray(observation, dtype=np.float32)
        if x.shape != (self.inputs,) or not np.isfinite(x).all():
            raise ValueError(f"学生策略需要 {self.inputs} 个有限观测值")
        return self.session.run(["actions"], {"obs": x[None]})[0][0]

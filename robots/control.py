"""速度指令使用机身系前向、左向和偏航角速度，PD 计算使用电机顺序。"""

import numpy as np


class JointPD:
    def command(self, requested):
        v = np.asarray(requested, dtype=float)
        if v.shape != (3,) or not np.isfinite(v).all():
            raise ValueError("速度指令必须包含 3 个有限数值")
        return np.clip(v, self.bounds[:, 0], self.bounds[:, 1])

    def torque(self, target, q, dq):
        """各仿真后端还需按对应 XML 的设置限制力矩。"""
        return self.kp * (target - q) - self.kd * dq

    def infer(self, angular, gravity, velocity, q, dq):
        state = self.observe(angular, gravity, velocity, q, dq)
        return self.set_action(self.predict(state))

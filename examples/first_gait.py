"""先看 480 维观测里的最后一帧，再核对一个动作是怎样作用到左膝上的。"""

from lab.gait import GaitEnv


def main():
    env = GaitEnv(horizon=300)
    # 可改为 (0.3, 0.0, 0.0)，观察降低速度以后第 1 秒的左膝。
    obs, _ = env.reset(seed=42, options={"command": (0.5, 0.0, 0.0)})
    total = 0.0
    try:
        for tick in range(1, 301):
            action = env.expert()
            if tick == 50:
                print("第 50 次决策前的速度指令", obs[42:45])
                print(f"上个动作的左膝分量 {obs[-29 + 9]:.5f}，本次 {action[9]:.5f}")
            obs, reward, fell, timeout, _ = env.step(action)
            total += reward
            if tick == 50:
                robot = env.robot
                motor = robot.names.index("left_knee_joint")
                print(
                    f"1 秒时左膝目标 {robot.policy.target[motor]:.5f} rad，"
                    f"实际 {robot.data.qpos[7 + motor]:.5f} rad"
                )
            if fell or timeout:
                print(f"第 {tick} 步结束，跌倒 {fell}，累计回报 {total:.3f}")
                break
    finally:
        env.close()


if __name__ == "__main__":
    main()

"""练习一。在项目根目录执行 ./sim lesson，改一个数，再运行一次。"""

from lab.robot import Robot

# 分别试试 0.2、0.5、0.8，单位 m/s。其余条件保持一致。
SPEED = 0.5
SECONDS = 6


def main():
    robot = Robot()  # 站在原点，加载 G1 模型和学过走路的策略
    command = (SPEED, 0.0, 0.0)  # 向前、向左、向左转
    x0 = robot.state()["position"][0]
    print("仿真时间   理想位移   实际位移   前向瞬时速度   左膝角度")
    for step in range(1, round(SECONDS / robot.dt) + 1):
        robot.step(command)  # 走过 0.02 秒，包含 10 次动力学计算
        if step % round(1 / robot.dt) == 0:
            state = robot.state()
            t = state["time"]
            x = state["position"][0] - x0
            vx = state["linear"][0]
            knee = state["q"][state["names"].index("left_knee_joint")]
            print(
                f"{t:5.1f} s   {t * SPEED:6.3f} m   {x:6.3f} m    {vx:6.3f} m/s     {knee:5.2f} rad"
            )


if __name__ == "__main__":
    main()

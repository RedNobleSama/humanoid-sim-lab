"""保留早期手册中的 T1 校验命令。通用入口使用 python -m isaac.verify_robot。"""

from .verify_robot import verify

if __name__ == "__main__":
    verify("t1")

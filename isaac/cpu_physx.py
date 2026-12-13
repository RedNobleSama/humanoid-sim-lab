"""兼容没有 CUDA 驱动的 Linux 主机，只在独立的 CPU 进程内启用。"""


def prepare():
    import warp as wp

    # Isaac Lab 3.0.0 的 ovphysx 关节缓冲区会无条件请求 pinned=True。
    # Warp 的锁页分配器依赖 CUDA。本实验所有数据都留在 CPU，无需异步显存传输。
    # 此修改仅作用于本次专用 Python 进程，不修改任何依赖文件。
    device = wp.get_device("cpu")
    if not wp.is_cuda_available():
        device.pinned_allocator = device.get_allocator(pinned=False)


if __name__ == "__main__":
    import sys

    prepare()
    from isaaclab.__main__ import main

    sys.exit(main())

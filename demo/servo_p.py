# -*- coding: utf-8 -*-
# 伺服控制机械臂来回振动。伺服控制的周期为 8ms，FPS = 125Hz，适合需要高速控制的场景。
import os
import jkrc
import time
import math

ABS = 0
Enable = True

robot = jkrc.RC(os.environ.get("JAKA_ROBOT_IP", "<your-robot-ip>"))
robot.login()
robot.power_on()
robot.enable_robot()

robot.servo_move_enable(Enable,is_block=True) #阻塞模式开启伺服运动模式

print("servo_p mode enabled")

# ===== 读取当前 TCP 位姿作为基准 =====
ret = robot.get_tcp_position()
if ret[0] != 0:
    raise RuntimeError("get_tcp_position failed")

base_pose = list(ret[1])   # [x, y, z, rx, ry, rz]

print("base_pose:", base_pose)

# ===== 伺服参数 =====
do_info = [0, 0, 1]
step_num = 5

amp_mm = 8.0              # 平移幅度
amp_rot = 0.01            # 姿态扰动
freq = 0.2                # Hz
dt = 0.008                # 8 ms

t = 0.0

try:
    while True:
        # === 生成笛卡尔往复轨迹 ===
        pose = base_pose.copy()
        # ---- 平移：X 方向往复 ----
        pose[0] = base_pose[0] + amp_mm * math.sin(2 * math.pi * freq * t)

        # ---- 姿态微扰：绕 Z 轴----
        pose[5] = base_pose[5] + amp_rot * math.sin(2 * math.pi * freq * t)

        # === 发送 servo_p ===
        t_start = time.perf_counter()
        ret = robot.servo_p(pose, ABS, step_num)
        t_end = time.perf_counter()
        servo_cost_ms = (t_end - t_start) * 1000.0
        print("servo_p cost: %.2f ms" % servo_cost_ms)
        if ret[0] != 0:
            print("servo_p error:", ret)
            break

        t += dt

except KeyboardInterrupt:
    print("Interrupted by user")

finally:
    robot.servo_move_enable(False)
    robot.logout()
    print("servo mode disabled")

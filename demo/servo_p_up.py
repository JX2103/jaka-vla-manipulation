# -*- coding: utf-8 -*-
# 伺服控制机械臂竖直向上移动 10cm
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

robot.servo_move_enable(Enable) #阻塞模式开启伺服运动模式

print("servo_p mode enabled")

# ===== 读取当前 TCP 位姿作为基准 =====
ret = robot.get_tcp_position()
if ret[0] != 0:
    raise RuntimeError("get_tcp_position failed")

base_pose = list(ret[1])   # [x, y, z, rx, ry, rz]

print("base_pose:", base_pose)

# ===== 伺服参数 =====
do_info = [0, 0, 1]
step_num = 1

try:
    for i in range(10):
        pose = robot.get_tcp_position()[1]
        pose[2] += 10 # 向上移动 10 mm
        ret = robot.servo_p(pose, ABS, step_num)
        time.sleep(0.01)
        
    time.sleep(100)

except KeyboardInterrupt:
    print("Interrupted by user")

finally:
    robot.servo_move_enable(False)
    robot.logout()
    print("servo mode disabled")

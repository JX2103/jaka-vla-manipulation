# -*- coding: utf-8 -*-
# 通过末端位姿控制机械臂移动，运行后会竖直向上移动 100mm, 底层会做插值和规划
import time
import os
import jkrc
# 运动模式
ABS  = 0
INCR = 1
# TCP目标位置（单位：mm）
tcp_pos = [0, 0, 20, 0, 0, 0]
# 返回机器人对象
robot = jkrc.RC(os.environ.get("JAKA_ROBOT_IP", "<your-robot-ip>"))
robot.login()         # 登录
robot.power_on()      # 上电
robot.enable_robot()  # 使能机器人
print("move1")
# 阻塞，沿z轴负方向以10mm/s运动30mm
for i in range(5):
    ret = robot.linear_move(tcp_pos, INCR, False, 50) # 每次向上移动 20mm， 移动速度为 50mm / s
    time.sleep(0.1)
print(ret[0])
time.sleep(3)
robot.logout()

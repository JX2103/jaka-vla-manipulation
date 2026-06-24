# 通过关节角度控制机械臂移动， 底层会做插值和规划
import time
import math
import os
import jkrc

# 运动模式
ABS  = 0
INCR = 1

# 关节目标角度（单位：弧度）
# joint_pos = [math.pi, math.pi/2, 0, math.pi/4, 0, 0]

joint_pos = [-1.4012362934003566, 2.0322434907915534, 1.6093864852363484, 0.8671196185312057, -1.4968148656207345, -0.58395182880174]

# 返回机器人对象
robot = jkrc.RC(os.environ.get("JAKA_ROBOT_IP", "<your-robot-ip>"))
robot.login()         # 登录
robot.power_on()      # 上电
robot.enable_robot()  # 使能机器人

ret = robot.get_joint_position()  
if ret[0] == 0:  
    print("the actual joint position is :",ret[1])  
else:  
    print("some things happend,the errcode is: ",ret[0])  
    
print("move1")

robot.joint_move(joint_pos, ABS, True, 0.1)
time.sleep(3)

robot.logout()
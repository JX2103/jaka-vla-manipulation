# -*- coding: utf-8 -*-    
# 获取末端位姿
import os
import jkrc  
    
robot = jkrc.RC(os.environ.get("JAKA_ROBOT_IP", "<your-robot-ip>"))#返回一个机器人对象  
ret = robot.login()#登录  
ret = robot.get_tcp_position()  
if ret[0] == 0:  
    print("the actual joint position is :",ret[1])  
else:  
    print("some things happend,the errcode is: ",ret[0])  
robot.logout()  #登出  

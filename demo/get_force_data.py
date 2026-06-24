# -*- coding: utf-8 -*- 
# 获取力传感器的读数   
import os
import jkrc  
    
robot = jkrc.RC(os.environ.get("JAKA_ROBOT_IP", "<your-robot-ip>"))#返回一个机器人对象  
ret = robot.login()#登录  

robot.set_torque_sensor_mode(1)
ret = robot.get_torque_sensor_data(1)
if ret[0] == 0:  
    print("the actual force data is :",ret[1])  
else:  
    print("some things happend,the errcode is: ",ret[0])  
robot.logout()  #登出  



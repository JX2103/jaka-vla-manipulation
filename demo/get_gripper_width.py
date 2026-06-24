# 获取夹爪宽度
import os
import jkrc
IO_CABINET  = 0  #控制柜面板IO
IO_TOOL = 1     #工具IO
IO_EXTEND = 2   #扩展IO
robot = jkrc.RC(os.environ.get("JAKA_ROBOT_IP", "<your-robot-ip>"))
robot.login()  
print(robot.get_analog_output(iotype = IO_EXTEND,index = 3))#    
robot.logout()  #登出

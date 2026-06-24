## 打开或者关闭夹爪

import os
import jkrc
IO_CABINET  = 0  #控制柜面板IO
IO_TOOL = 1     #工具IO
IO_EXTEND = 2   #扩展IO
robot = jkrc.RC(os.environ.get("JAKA_ROBOT_IP", "<your-robot-ip>")) # jaka 机器人的 IP 地址
robot.login()  
ret = robot.set_analog_output(iotype = IO_EXTEND,index = 3,value = 700) # 设置夹爪宽度为 700, 范围在 0 - 1000 之间，0 代表完全闭合夹爪，1000 代表完全打开夹爪 
print(ret)
robot.logout()  #登出

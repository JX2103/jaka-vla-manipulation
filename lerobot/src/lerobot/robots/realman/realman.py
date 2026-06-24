# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any, Dict
import threading
import subprocess
import math
import time

import numpy as np
import torch
import time
import math
from scipy.spatial.transform import Rotation as R

from Robotic_Arm.rm_robot_interface import *

# from openpi_client import image_tools, websocket_client_policy
from joyconrobotics import JoyconRobotics
from lerobot.common.robot_devices.robots.configs import RealmanRobotConfig
from lerobot.common.robot_devices.robots.utils import Robot
from lerobot.common.robot_devices.cameras.utils import make_cameras_from_configs


# # 用于存储当前被按下的键的集合
# current_pressed_keys = set()
# # 用于保护访问 current_pressed_keys 的锁，防止多线程问题
# keys_lock = threading.Lock()


# def on_press(key):
#     """处理键盘按下事件"""
#     with keys_lock:
#         # 将按下的键添加到集合中
#         current_pressed_keys.add(key)
#     # print(f"Pressed: {key}, Current pressed: {current_pressed_keys}")  # 调试用


# def on_release(key):
#     """处理键盘释放事件"""
#     with keys_lock:
#         # 从集合中移除释放的键
#         # 注意：有些特殊键（如Shift、Ctrl）可能会有多次press/release事件
#         # set() 的 add/remove  handles this gracefully
#         if key in current_pressed_keys:
#             current_pressed_keys.remove(key)
#         # print(f"Released: {key}, Current pressed: {current_pressed_keys}")  # 调试用

#     # 如果按下的是 'Esc' 键，停止监听
#     if key == keyboard.Key.esc:
#         print("Esc pressed, stopping listener.")
#         return False  # 返回 False 停止监听器


class RealmanRobot(Robot):
    """
    Realman robot device implementation.
    """

    def __init__(self, config: RealmanRobotConfig):
        self.config = config
        self.robot_type = "realman"
        self.features = {}  # TODO: Define robot features
        self._is_connected = False
        # TODO: Initialize the Robotic_Arm API client
        self.thread_mode = None  # Initialize thread_mode
        self.robot = None  # Initialize robot
        self.handle = None  # Initialize handle
        self._script_process = None  # Initialize script process

        self.cameras = make_cameras_from_configs(self.config.cameras)
        self.joyconrobotics_right = None

        self.gripper_state = 0

        # self.client = websocket_client_policy.WebsocketClientPolicy(host=config.host_ip, port=config.host_port)
        # listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        # listener.start()

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @property
    def motor_features(self) -> dict:
        num_joints = 6

        return {
            "action": {
                "dtype": "float32",
                "shape": (num_joints + 1,),
                "names": [f"joint_{i}" for i in range(num_joints)] + ["gripper"],
            },
            "observation.state": {
                "dtype": "float32",
                "shape": (num_joints + 1,),
                "names": [f"joint_{i}" for i in range(num_joints)] + ["gripper"],
            },
        }

    @property
    def camera_features(self) -> dict:
        cam_ft = {}
        for cam_key, cam in self.cameras.items():
            key = f"observation.images.{cam_key}"
            cam_ft[key] = {
                "shape": (cam.height, cam.width, cam.channels),
                "names": ["height", "width", "channels"],
                "info": None,
            }
        return cam_ft

    def connect(self):
        """
        Connect to the Realman robot.
        """
        if not self._is_connected:
            print("Connecting to Realman robot...")
            # TODO: Implement connection logic using Robotic_Arm API
            self.thread_mode = rm_thread_mode_e(self.config.mode)
            self.robot = RoboticArm(self.thread_mode)
            self.handle = self.robot.rm_create_robot_arm(self.config.ip, self.config.port, self.config.level)
            if self.handle.id == -1:
                print("\nFailed to connect to the robot arm\n")
                exit(1)
            else:
                self._is_connected = True
                print(f"\nSuccessfully connected to the robot arm: {self.handle.id}\n")
                # Execute the script in the background

                try:
                    self._script_process = subprocess.Popen(["/home/shared_workspace/ROS/realman_ws/start.sh"])
                    print(f"Started script with PID: {self._script_process.pid}")
                    time.sleep(2)
                    subprocess.run(["/home/shared_workspace/ROS/realman_ws/open.sh"], check=True)
                except FileNotFoundError:
                    print("Error: Script file not found.")
                except Exception as e:
                    print(f"Error starting script: {e}")

            if self.config.tele_mode == "joy":
                ## realman pose initialization
                self.init_rmpose = {
                    "x": -0.380,
                    "y": 0.000,
                    "z": 0.445,
                    "rx": 0,
                    "ry": math.pi / 2,
                    "rz": math.pi,
                }
                # self.init_rmpose = {'x':-0.228, "y": 0.000, "z": 0.324, "rx": -math.pi, "ry": 0, "rz": 0,}
                action = {}
                action["target_pose"] = [
                    self.init_rmpose["x"],
                    self.init_rmpose["y"],
                    self.init_rmpose["z"],
                    self.init_rmpose["rx"],
                    self.init_rmpose["ry"],
                    self.init_rmpose["rz"],
                ]
                action["gripper"] = 1
                print(f"initial Action: {action}")
                pose = action["target_pose"]
                v = 20
                r = 0
                connect = 0
                block = 1
                movej_p_result = self.robot.rm_movej_p(pose, v, r, connect, block)
                # 设置关节速度限制
                # joint_vel_limits = [180, 180, 225, 225, 225, 225]  # 每个关节的速度限制，单位为度/秒
                # for jointnum in range(6):
                #     self.robot.rm_set_joint_max_speed(int(jointnum+1), joint_vel_limits[jointnum])
                # 高速网口
                # if self.robot.Set_High_Speed_Eth(1, True)==0:
                #     print("成功配置高速网口")
                ## joy initialization
                offset_position_m = action["target_pose"][:3]
                offset_euler_rad = action["target_pose"][3:]
                try:
                    joyconrobotics_right = JoyconRobotics(
                        device="right", pitch_down_double=False, pure_xz=False
                    )  # , dof_speed=[0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
                except:
                    joyconrobotics_right = JoyconRobotics(
                        device="left",
                        offset_position_m=offset_position_m,
                        pitch_down_double=False,
                        offset_euler_rad=offset_euler_rad,
                        euler_reverse=[1, 1, 1],
                        direction_reverse=[-1, -1, 1],
                        pure_xz=False,
                    )  # , dof_speed=[0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
                self.joyconrobotics_right = joyconrobotics_right

            else:
                pass

            for name, camera in self.cameras.items():
                camera.connect()
                print(f"Connected to camera: {name}")

            print("Connected to Realman robot.")

    def run_calibration(self):
        """
        Run calibration for the Realman robot.
        """
        print("Running Realman robot calibration...")
        # TODO: Implement calibration logic using Robotic_Arm API
        pass

    def teleop_step(self, record_data=False):
        """
        Perform a teleoperation step.
        """
        # TODO: Implement teleoperation step logic using Robotic_Arm API
        # This method should read input (e.g., from a joystick or keyboard)
        # and send corresponding commands to the robot.
        print("Performing Realman robot teleop step...")
        # observation = self.capture_observation()
        observation = None
        # action = self._get_teleop_action(observation)  # Implement _get_teleop_action based on your input method
        # ret, pose = self._get_current_pose()
        # if ret != 0:
        #     print("\nFailed to get current pose\n")
        #     return None
        orientation_output = [self.init_rmpose["rx"], self.init_rmpose["ry"], self.init_rmpose["rz"]]
        if self.config.tele_mode == "joy":
            joypose, gripper, control_button = self.joyconrobotics_right.get_control()
            r4 = R.from_euler("xyz", [joypose[3], joypose[4], joypose[5]], degrees=False)
            q_init = R.from_euler(
                "xyz", [self.init_rmpose["rx"], self.init_rmpose["ry"], self.init_rmpose["rz"]], degrees=False
            )
            orientation_output = (r4 * q_init).as_quat(scalar_first=True).tolist()
            offset = {"x": joypose[0], "y": joypose[1], "z": joypose[2], "rx": joypose[3], "ry": joypose[4], "rz": joypose[5]}
        else:
            gripper = 0
            offset = {"x": 0, "y": 0, "z": 0, "rx": 0, "ry": 0, "rz": 0}

        action = {}
        action["target_pose"] = [
            self.init_rmpose["x"] - offset["x"],
            self.init_rmpose["y"] - offset["y"],
            self.init_rmpose["z"] + offset["z"],
        ] + orientation_output
        # action["target_pose"] = [offset["x"], offset["y"], offset["z"], offset["rx"], offset["ry"], offset["rz"]]
        action["gripper"] = gripper
        # action_chunk = self.client.infer(observation)["actions"]
        # print(action_chunk)
        # Check if gripper is non-zero or any offset is non-zero
        if gripper != 0 or any(value != 0 for value in offset.values()):
            print(f"Action: {action}")
            self.send_action(action)
        return observation, action

    def capture_observation(self) -> Dict[str, Any]:
        """
        Capture observations from the Realman robot (e.g., joint states, sensor data, camera images).
        """
        print("Capturing Realman robot observation...")
        # TODO: Implement observation capture logic using Robotic_Arm API
        # Return a dictionary of observations.
        # camera_ret, camera_frame = self.camera_cap.read()
        # wrist_camera_ret, wrist_camera_frame = self.wrist_camera_cap.read()
        ret, joint_state = self._get_current_joint_position()
        observations = {}
        for name, camera in self.cameras.items():
            observations[f"observation.images.{name}"] = torch.from_numpy(camera.async_read())
        observations["observation.state"] = torch.from_numpy(
            np.concatenate((joint_state, np.array([1], dtype=joint_state.dtype)))
        )
        # observations["observation/joint_position"] = torch.from_numpy(joint_state)
        # observations["observation/gripper_position"] = torch.from_numpy(np.zeros(1, dtype=np.float32))

        # observations = {
        #     "observation/exterior_image_1_left": torch.from_numpy(np.random.randint(256, size=(224, 224, 3), dtype=np.uint8)),
        #     "observation/wrist_image_left": torch.from_numpy(np.random.randint(256, size=(224, 224, 3), dtype=np.uint8)),
        #     "observation/joint_position": torch.from_numpy(joint_state),
        #     "observation/gripper_position": torch.from_numpy(np.zeros(1, dtype=np.float32)),
        # }

        return observations

    def send_action(self, action: Any) -> torch.Tensor:
        """
        Send an action to the Realman robot.
        """
        print(f"Sending action to Realman robot: {action}")
        # TODO: Implement action sending logic using Robotic_Arm API
        # self.robotic_arm_client.send_action(action)
        if self.config.tele_mode:
            gripper = action["gripper"]
            if gripper == self.gripper_state:
                pass
            elif gripper == 1:
                # Execute ros2 service call for gripper 1
                # subprocess.run(["/home/shared_workspace/ROS/realman_ws/open.sh"], check=True)
                subprocess.Popen(["/home/shared_workspace/ROS/realman_ws/open.sh"])
                self.gripper_state = gripper
            else:
                # Execute ros2 service call for gripper 2
                # subprocess.run(["/home/shared_workspace/ROS/realman_ws/close.sh"], check=True)
                subprocess.Popen(["/home/shared_workspace/ROS/realman_ws/close.sh"])
                self.gripper_state = gripper

            # else: do nothing for other gripper values

            pose = action["target_pose"]
            # movej_p_result = self.robot.rm_movep_follow(pose)
            ##位姿透传模式
            # if not all(flag == 0 for flag in self.robot.rm_get_joint_err_flag()["err_flag"]) or \
            #     not all(flag == 0 for flag in self.robot.rm_get_joint_err_flag()["brake_state"]):
            #     print("errcode: ", self.robot.rm_get_joint_err_flag())
            #     exit(1)
            # for jointidx in range(6):
            #     self.robot.rm_set_joint_clear_err(jointidx+1)
            # movej_p_result = self.robot.rm_movep_canfd(pose, False)
            ## 角度透传模式
            period = 0.005  # 设置透传周期（如 5ms）
            delta_range = 1  # 响应10次，开始不响应
            current_joint_angles = self.robot.rm_get_joint_degree()
            if current_joint_angles is None:
                raise ValueError("无法读取当前关节位姿")
            params = rm_inverse_kinematics_params_t(current_joint_angles[1], pose, 0)
            jointres = self.robot.rm_algo_inverse_kinematics(params)
            if jointres[0] == 0:
                ##插值
                # delta_rad_list = []
                # joint_num = len(jointres[1])
                # for jutindex in range(joint_num):
                #     delta_rad = (jointres[1][jutindex]-current_joint_angles[1][jutindex])/(delta_range)
                #     delta_rad_list.append(delta_rad)
                # for mov_index in range(delta_range):
                #     target_joint = []
                #     for jutindex in range(joint_num):
                #         target_joint.append(current_joint_angles[1][jutindex]+(mov_index+1)*delta_rad_list[jutindex])
                #     # movej_p_result = 0
                #     movej_p_result = self.robot.rm_movej_canfd(target_joint, False)
                movej_p_result = self.robot.rm_movej_canfd(jointres[1], False)
                # time.sleep(period)  # 保持周期稳定
            else:
                movej_p_result = 1
                print("Warning! 关节位姿逆解有问题", jointres)

            if movej_p_result == 0:
                print("\nmovej_p motion succeeded\n")
            else:
                print("\nmovej_p motion failed, Error code: ", movej_p_result, "\n")
        else:
            action_np = action.numpy()
            v = 20
            r = 0
            connect = 1
            block = 0
            num_rows = len(action_np)
            for i, row in enumerate(action_np):
                print(row)
                target_joint = row[[0, 1, 3, 4, 5, 6]] / math.pi * 180.0
                gripper = row[-1]
                if i == num_rows - 1:
                    connect = 0
                self.robot.rm_movej(target_joint, v, r, connect, block)

            last_row = action[-1].clone()
            last_row = torch.cat((last_row[:2], last_row[3:]))

            if last_row[-1] > 0.5:
                if self.gripper_state == 0:
                    subprocess.Popen(["/home/shared_workspace/ROS/realman_ws/open.sh"])
                    self.gripper_state = 1
            else:
                if self.gripper_state == 1:
                    subprocess.Popen(["/home/shared_workspace/ROS/realman_ws/close.sh"])
                    self.gripper_state = 0

            last_row[-1] = self.gripper_state
            last_row = last_row.to(torch.float32)
            # 只返回修改后的最后一行
            return last_row

    def disconnect(self):
        """
        Disconnect from the Realman robot.
        """
        if self._is_connected:
            print("Disconnecting from Realman robot...")
            # Terminate the script process if it's running
            if self._script_process and self._script_process.poll() is None:
                print(f"Terminating script with PID: {self._script_process.pid}")
                self._script_process.terminate()
                try:
                    self._script_process.wait(timeout=5)  # Wait for process to terminate
                except subprocess.TimeoutExpired:
                    print("Script termination timed out, killing process.")
                    self._script_process.kill()
            self._script_process = None

            # TODO: Implement disconnection logic using Robotic_Arm API
            handle = self.robot.rm_delete_robot_arm()
            if handle == 0:
                self._is_connected = False
                print("\nSuccessfully disconnected from the robot arm\n")
            else:
                print("\nFailed to disconnect from the robot arm\n")

            for _, camera in self.cameras.items():
                camera.disconnect()

            print("Disconnected from Realman robot.")

    def _get_teleop_action(self, observation: Dict[str, Any]) -> Any:
        """
        Helper method to get teleoperation action based on input.
        Implement this based on your teleoperation input method (e.g., keyboard, joystick).
        """
        # TODO: Implement teleoperation input reading and action generation
        print("Getting teleop action...")
        # Example: return a dummy action
        return {"joint_target": [0.0] * 6, "gripper_target": 0.0}

    # def _get_keyboard_input(self):
    #     """
    #     Helper method to get keyboard input for teleoperation using pynput.
    #     Returns a dictionary representing the desired action based on key presses.
    #     Returns None if no relevant key is pressed.
    #     """
    #     offset = {}
    #     move_amount = 0.002  # meters
    #     rotate_amount = 0.02  # radians

    #     # Initialize offset values
    #     offset["x"] = 0
    #     offset["y"] = 0
    #     offset["z"] = 0
    #     offset["rx"] = 0
    #     offset["ry"] = 0
    #     offset["rz"] = 0
    #     gripper = 0

    #     print("current_pressed_keys:", current_pressed_keys)  # Debugging line

    #     with keys_lock:
    #         if keyboard.KeyCode.from_char("w") in current_pressed_keys:
    #             offset["x"] = move_amount
    #         elif keyboard.KeyCode.from_char("s") in current_pressed_keys:
    #             offset["x"] = -move_amount
    #         if keyboard.KeyCode.from_char("a") in current_pressed_keys:
    #             offset["y"] = move_amount
    #         elif keyboard.KeyCode.from_char("d") in current_pressed_keys:
    #             offset["y"] = +move_amount
    #         if keyboard.KeyCode.from_char("q") in current_pressed_keys:
    #             offset["z"] = move_amount
    #         elif keyboard.KeyCode.from_char("e") in current_pressed_keys:
    #             offset["z"] = -move_amount
    #         if keyboard.KeyCode.from_char("i") in current_pressed_keys:
    #             offset["rx"] = rotate_amount
    #         elif keyboard.KeyCode.from_char("k") in current_pressed_keys:
    #             offset["rx"] = -rotate_amount
    #         if keyboard.KeyCode.from_char("j") in current_pressed_keys:
    #             offset["ry"] = rotate_amount
    #         elif keyboard.KeyCode.from_char("l") in current_pressed_keys:
    #             offset["ry"] = -rotate_amount
    #         if keyboard.KeyCode.from_char("u") in current_pressed_keys:
    #             offset["rz"] = rotate_amount
    #         elif keyboard.KeyCode.from_char("o") in current_pressed_keys:
    #             offset["rz"] = -rotate_amount
    #         if keyboard.KeyCode.from_char("c") in current_pressed_keys:
    #             gripper = 1
    #         elif keyboard.KeyCode.from_char("v") in current_pressed_keys:
    #             gripper = 2

    #     return offset, gripper

    def _get_current_pose(self):
        """
        Helper method to get the current pose of the robot.
        """
        ret, state = self.robot.rm_get_current_arm_state()
        if ret == 0:
            return ret, {
                "x": state["pose"][0],
                "y": state["pose"][1],
                "z": state["pose"][2],
                "rx": state["pose"][3],
                "ry": state["pose"][4],
                "rz": state["pose"][5],
            }

        return ret, None

    def _get_current_joint_position(self):
        """
        Helper method to get the current pose of the robot.
        """
        ret, state = self.robot.rm_get_current_arm_state()
        if ret == 0:
            # Insert 0 at index 2 of the joint state array
            joint_state_with_zero = np.array(state["joint"]) / 180.0 * math.pi
            return ret, joint_state_with_zero.astype(np.float32)

        return ret, None

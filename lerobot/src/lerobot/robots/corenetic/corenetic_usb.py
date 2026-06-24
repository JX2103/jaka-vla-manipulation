import os
import sys
import threading
from functools import cached_property
from typing import Any

sys.path.append("/home/liyao" + "/lib")

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from RobotLib import Robot as CoreneticRobot
from scipy.spatial.transform import Rotation as R
from sensor_msgs.msg import CompressedImage, JointState

from lerobot.errors import DeviceNotConnectedError

from .. import Robot
from lerobot.cameras.realsense import RealSenseCamera, RealSenseCameraConfig
from lerobot.cameras import ColorMode, Cv2Rotation
from .config_corenetic import CoreneticConfig
import math


def pose_to_matrix(pose):
    """Converts a pose [t_x, t_y, t_z, q_w, q_x, q_y, q_z] to a 4x4 transformation matrix."""
    t = np.array(pose[:3])
    q_wxyz = np.array(pose[3:])
    q_xyzw = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])
    r = R.from_quat(q_xyzw)
    T = np.eye(4)
    T[:3, :3] = r.as_matrix()
    T[:3, 3] = t
    return T


def quat_to_rot_matrix(q):
    """
    四元数转旋转矩阵
    输入: q = [qw, qx, qy, qz] (注意顺序！)
    输出: R(3x3) - 从世界坐标系到传感器坐标系的旋转矩阵
    注意: 机器人返回的四元数表示传感器在世界坐标系中的姿态
          我们需要其转置(逆)来得到世界到传感器的变换
    """
    qw, qx, qy, qz = q
    n = np.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
    if n == 0:
        raise ValueError("零范数四元数")
    qw /= n; qx /= n; qy /= n; qz /= n
    
    xx = qx*qx; yy = qy*qy; zz = qz*qz
    xy = qx*qy; xz = qx*qz; yz = qy*qz
    xw = qx*qw; yw = qy*qw; zw = qz*qw
    
    # 这是从传感器到世界的旋转矩阵
    R_sensor_to_world = np.array([
        [1 - 2*(yy+zz),     2*(xy - zw),     2*(xz + yw)],
        [    2*(xy + zw), 1 - 2*(xx+zz),     2*(yz - xw)],
        [    2*(xz - yw),     2*(yz + xw), 1 - 2*(xx+yy)]
    ], dtype=float)
    
    # 返回转置，得到从世界到传感器的旋转
    return R_sensor_to_world.T


def matrix_to_pose(T):
    """Converts a 4x4 transformation matrix to a pose [t_x, t_y, t_z, q_w, q_x, q_y, q_z]."""
    r = R.from_matrix(T[:3, :3])
    q_xyzw = r.as_quat()
    q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
    t = T[:3, 3]
    return np.concatenate((t, q_wxyz))


def mapping(raw_input):
    """Applies a quadratic mapping to the raw input, preserving the sign."""
    return np.sign(raw_input) * (raw_input**2)



class ForceCalibrator:
    def __init__(self, npz_file):
        data = np.load(npz_file)

        self.params = data
        self.bias_force = data["bias_force"]
        self.bias_torque = data["bias_torque"]
        self.mass = float(data["mass"])
        self.com = data["com"]
        self.gravity = float(data["gravity"])

        print("[Force2Music] Calibration loaded")
        print("  mass =", self.mass)
        print("  bias_force =", self.bias_force)
        print("  bias_torque =", self.bias_torque)

    def compensate_ft(self,raw_ft, R):
        """
        使用标定参数补偿六维力数据
        raw_ft: (6,) [fx,fy,fz,mx,my,mz]
        R: (3,3) 旋转矩阵 (世界坐标系到传感器坐标系)
        params: 标定参数字典
        返回: net_ft (6,) 补偿后的六维力
        """
        params = self.params
        raw_ft = np.asarray(raw_ft).reshape(6,)
        f_raw = raw_ft[:3]
        tau_raw = raw_ft[3:]
        
        bf = params['bias_force']
        bt = params['bias_torque']
        m = params['mass']
        com = params['com']
        gravity = params['gravity']
        
        g_vec_world = np.array([0.0, 0.0, -gravity], dtype=float)
        g_s = R.dot(g_vec_world)
        
        f_grav = m * g_s
        tau_grav = np.cross(m * com, g_s)
        
        f_net = f_raw - (bf + f_grav)
        tau_net = tau_raw - (bt + tau_grav)
        
        return np.concatenate([f_net, tau_net])
    
class CameraNode(Node):
    def __init__(self):
        super().__init__("corenetic_camera_subscriber")
        self.bridge = CvBridge()
        self._latest_msg_camera_head_front = None
        self._latest_msg_left_camera = None
        self._latest_msg_right_camera = None
        self._latest_msg_gelsight_left = None
        self.create_subscription(
            CompressedImage, "/camera_head_front/color/image_raw/compressed", self.camera_head_front_callback, 10
        )
        self.create_subscription(CompressedImage, "/left/color/image_raw/compressed", self.left_camera_callback, 10)
        self.create_subscription(CompressedImage, "/right/color/image_raw/compressed", self.right_camera_callback, 10)
        self.create_subscription(CompressedImage, "/gelsight_left/marker_img", self.gelsight_left_callback, 10)

    def camera_head_front_callback(self, msg):
        self._latest_msg_camera_head_front = msg

    def left_camera_callback(self, msg):
        self._latest_msg_left_camera = msg

    def right_camera_callback(self, msg):
        self._latest_msg_right_camera = msg

    def gelsight_left_callback(self, msg):
        self._latest_msg_gelsight_left = msg

    @property
    def head_camera_msg(self):
        return self._latest_msg_camera_head_front

    @property
    def left_camera_msg(self):
        return self._latest_msg_left_camera

    @property
    def right_camera_msg(self):
        return self._latest_msg_right_camera
    
    @property
    def gelsight_left_msg(self):
        return self._latest_msg_gelsight_left


class Corenetic(Robot):
    """
    Corenetic robot class.
    """

    config_class = CoreneticConfig
    name = "corenetic"

    def __init__(self, config: CoreneticConfig):
        self.config = config
        self.robot_type = "corenetic"

        if not rclpy.ok():
            rclpy.init()

        self.camera_node = None
        self.ros_thread = None
        self.robot = None
        self.T_B_C = None
        self.T_B_C_inv = None
        self.T_EE_TCP = None
        self.T_TCP_EE = None
        self.record_publisher = None
        self.realsense_camera: RealSenseCamera | None = None

        self.safety = True
        self.max_force = 0
        class Camera:
            def __init__(self, height, width, channels, fps):
                self.height = height
                self.width = width
                self.channels = channels
                self.fps = fps

        if self.config.realsense_camera_config is not None:
            self.realsense_camera = RealSenseCamera(self.config.realsense_camera_config)
            # self.cameras = {
            # "realsense_rgb": Camera(
            #     self.realsense_camera.height, self.realsense_camera.width, 3, self.realsense_camera.fps
            # ),
            # "realsense_depth": Camera(
            #     self.realsense_camera.height, self.realsense_camera.width, 1, self.realsense_camera.fps
            # ),
            # }
            
            head_cam_hlch = [self.realsense_camera.height, self.realsense_camera.width, 3, 15]
        else:
            head_cam_hlch = [360, 640, 3, 15]
        if self.config.component_type == 1:  # Left arm
            self.cameras = {
                "head_camera": Camera(head_cam_hlch[0], head_cam_hlch[1], head_cam_hlch[2], head_cam_hlch[3]),
                "wrist_left_camera": Camera(360, 640, 3, 15),
                # "gelsight_left": Camera(240, 320, 3, 15),
            }
        else:  # Right arm
            self.cameras = {
                "head_camera": Camera(head_cam_hlch[0], head_cam_hlch[1], head_cam_hlch[2], head_cam_hlch[3]),
                "wrist_right_camera": Camera(360, 640, 3, 15),
                # "gelsight_left": Camera(240, 320, 3, 15),
            }
            
        if hasattr(self.config, 'calibration_file') and self.config.calibration_file:
            self.calib = ForceCalibrator(self.config.calibration_file)
        else:
            self.calib = None

        # self.camera_node = CameraNode()
        # self.record_publisher = self.camera_node.create_publisher(JointState, '/record_signal', 10)

    @property
    def _state_ft(self) -> dict[str, type]:
        if self.config.component_type == 1:
            return {
                "ee_x_left": float,
                "ee_y_left": float,
                "ee_z_left": float,
                "ee_roll_left": float,
                "ee_pitch_left": float,
                "ee_yaw_left": float,
                "gripper_left": float,
                "fx_left": float,
                "fy_left": float,
                "fz_left": float,
                "mx_left": float,
                "my_left": float,
                "mz_left": float,
                "effort_joint0_left": float,
                "effort_joint1_left": float,
                "effort_joint2_left": float,    
                "effort_joint3_left": float,
                "effort_joint4_left": float,
                "effort_joint5_left": float,
                "effort_joint6_left": float,
                "ang_joint0_left": float,
                "ang_joint1_left": float,
                "ang_joint2_left": float,
                "ang_joint3_left": float,
                "ang_joint4_left": float,
                "ang_joint5_left": float,
                "ang_joint6_left": float,
            }
        elif self.config.component_type == 2:
            return {
                "ee_x_right": float,
                "ee_y_right": float,
                "ee_z_right": float,
                "ee_roll_right": float,
                "ee_pitch_right": float,
                "ee_yaw_right": float,
                "gripper_right": float,
                "fx_right": float,
                "fy_right": float,
                "fz_right": float,
                "mx_right": float,
                "my_right": float,
                "mz_right": float,
                "effort_joint0_right": float,
                "effort_joint1_right": float,
                "effort_joint2_right": float,    
                "effort_joint3_right": float,
                "effort_joint4_right": float,
                "effort_joint5_right": float,
                "effort_joint6_right": float,
                "ang_joint0_right": float,
                "ang_joint1_right": float,
                "ang_joint2_right": float,
                "ang_joint3_right": float,
                "ang_joint4_right": float,
                "ang_joint5_right": float,
                "ang_joint6_right": float,
            }

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        cam_ft = {}
        for cam_key, cam in self.cameras.items():
            cam_ft[cam_key] = (cam.height, cam.width, cam.channels)
        return cam_ft

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._state_ft, **self._cameras_ft}

    @property
    def _action_ft(self) -> dict[str, type]:
        if self.config.component_type == 1:
            return dict.fromkeys(
                (
                    "ee_x_left",
                    "ee_y_left",
                    "ee_z_left",
                    "ee_roll_left",
                    "ee_pitch_left",
                    "ee_yaw_left",
                    "gripper_left",
                ),
                float,
            )
        else:
            return dict.fromkeys(
                (
                    "ee_x_right",
                    "ee_y_right",
                    "ee_z_right",
                    "ee_roll_right",
                    "ee_pitch_right",
                    "ee_yaw_right",
                    "gripper_right",
                ),
                float,
            )

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._action_ft

    @property
    def is_calibrated(self) -> bool:
        return True

    @property
    def is_connected(self) -> bool:
        return self.robot is not None

    def configure(self):
        return super().configure()

    def calibrate(self):
        return super().calibrate()

    def connect(self):
        self.robot = CoreneticRobot(self.config.robot_ip, "", "")

        # Initialize camera node after the main robot connection is established
        self.camera_node = CameraNode()
        self.ros_thread = threading.Thread(target=rclpy.spin, args=(self.camera_node,), daemon=True)
        self.ros_thread.start()

        self.record_publisher = self.camera_node.create_publisher(JointState, '/record_signal', 10)

        if self.realsense_camera is not None:
            self.realsense_camera.connect()
            print("RealSense camera connected.")
            
        while True:
            camera_msgs = {
                'head_camera': self.camera_node.head_camera_msg,
                'left_camera': self.camera_node.left_camera_msg,
                'right_camera': self.camera_node.right_camera_msg,
                # 'gelsight_left': self.camera_node.gelsight_left_msg,
            }

            # Find out which messages are still None
            missing = [name for name, msg in camera_msgs.items() if msg is None]

            if not missing:
                break  

            print(f"Waiting for camera topics to be available... Missing: {', '.join(missing)}")
  
            import time

            time.sleep(0.1)

        self.robot.set_arm_enable(self.config.component_type, 1)
        self.robot.set_arm_mode(self.config.component_type, 1)
        self.robot.set_arm_state(self.config.component_type, 0)
        self.robot.set_gripper_enable(self.config.component_type, 1)
        self.robot.set_gripper_mode(self.config.component_type, 1)

        success, transform_B_C = self.robot.get_tf_transform(self.config.base_frame, self.config.chest_frame)
        if not success:
            print(f"Failed to get transform from {self.config.base_frame} to {self.config.chest_frame}")
            sys.exit(1)

        # Convert the pose of chest_link in base_link to a transformation matrix
        self.T_B_C = pose_to_matrix(transform_B_C)
        self.T_B_C_inv = np.linalg.inv(self.T_B_C)

        # 2. Get transform from end-effector to TCP
        success_ee, initial_ee_pose = self.robot.get_arm_end_pose(self.config.component_type)
        success_tcp, initial_tcp_pose = self.robot.get_arm_position(self.config.component_type)
        if not success_ee or not success_tcp:
            print("Failed to get initial end-effector or tool pose.")
            sys.exit(1)

        T_C_EE_initial = pose_to_matrix(initial_ee_pose)
        T_C_TCP_initial = pose_to_matrix(initial_tcp_pose)
        self.T_EE_TCP = np.linalg.inv(T_C_EE_initial) @ T_C_TCP_initial
        self.T_TCP_EE = np.linalg.inv(self.T_EE_TCP)

    def disconnect(self):
        if not self.is_connected:
            raise DeviceNotConnectedError(
                "Corenetic is not connected. You need to run `robot.connect()` before `disconnect()`."
            )
        if self.camera_node:
            self.camera_node.destroy_node()
        if self.realsense_camera is not None:
            self.realsense_camera.disconnect()
            print("RealSense camera disconnected.")
        if rclpy.ok():
            rclpy.shutdown()
        self.robot = None

    def get_observation(self) -> dict[str, Any]:
        T_C_TCP_current = self._get_current_tcp_pose()
        current_tcp_pos = T_C_TCP_current[:3, 3].tolist()
        current_tcp_euler = R.from_matrix(T_C_TCP_current[:3, :3]).as_euler("xyz", degrees=False).tolist()
        if self.config.component_type == 1:
            obs_dict = {
                "ee_x_left": current_tcp_pos[0],
                "ee_y_left": current_tcp_pos[1],
                "ee_z_left": current_tcp_pos[2],
                "ee_roll_left": current_tcp_euler[0],
                "ee_pitch_left": current_tcp_euler[1],
                "ee_yaw_left": current_tcp_euler[2],
            }
            success, gripper_pos = self.robot.get_gripper_position(self.config.component_type)
            if not success:
                print("Warning: Failed to get gripper position.")
                print("Warning: Failed to get gripper position.")
                print("Warning: Failed to get gripper position.")
                print("Warning: Failed to get gripper position.")
                print("Warning: Failed to get gripper position.")

                # sys.exit(1)
                gripper_pos = 0. 
            obs_dict["gripper_left"] = gripper_pos
            
            left_arm_ids = [6, 7, 8, 9, 10, 11, 12]
            # 调用API
            success, position, velocity, effort = self.robot.get_joint_state(left_arm_ids)
            if not success:
                print("Failed to get gripper position.")
                sys.exit(1)
            obs_dict["effort_joint0_left"] = effort[0]
            obs_dict["effort_joint1_left"] = effort[1]
            obs_dict["effort_joint2_left"] = effort[2]
            obs_dict["effort_joint3_left"] = effort[3]  
            obs_dict["effort_joint4_left"] = effort[4]
            obs_dict["effort_joint5_left"] = effort[5]
            obs_dict["effort_joint6_left"] = effort[6]
            
            obs_dict["ang_joint0_left"] = position[0]
            obs_dict["ang_joint1_left"] = position[1]
            obs_dict["ang_joint2_left"] = position[2]
            obs_dict["ang_joint3_left"] = position[3]
            obs_dict["ang_joint4_left"] = position[4]
            obs_dict["ang_joint5_left"] = position[5]
            obs_dict["ang_joint6_left"] = position[6]

           
        else:
            obs_dict = {
                "ee_x_right": current_tcp_pos[0],
                "ee_y_right": current_tcp_pos[1],
                "ee_z_right": current_tcp_pos[2],
                "ee_roll_right": current_tcp_euler[0],
                "ee_pitch_right": current_tcp_euler[1],
                "ee_yaw_right": current_tcp_euler[2],
            }
            success, gripper_pos = self.robot.get_gripper_position(self.config.component_type)
            if not success:
                print("Failed to get gripper position.")
                sys.exit(1)
            obs_dict["gripper_right"] = gripper_pos

            right_arm_ids = [13, 14, 15, 16, 17, 18, 19]
            # 调用API
            success, position, velocity, effort = self.robot.get_joint_state(right_arm_ids)
            if not success:
                print("Failed to get gripper position.")
                sys.exit(1)
            obs_dict["effort_joint0_right"] = effort[0]
            obs_dict["effort_joint1_right"] = effort[1]
            obs_dict["effort_joint2_right"] = effort[2]
            obs_dict["effort_joint3_right"] = effort[3]
            obs_dict["effort_joint4_right"] = effort[4]
            obs_dict["effort_joint5_right"] = effort[5]
            obs_dict["effort_joint6_right"] = effort[6]

            obs_dict["ang_joint0_right"] = position[0]
            obs_dict["ang_joint1_right"] = position[1]
            obs_dict["ang_joint2_right"] = position[2]
            obs_dict["ang_joint3_right"] = position[3]
            obs_dict["ang_joint4_right"] = position[4]
            obs_dict["ang_joint5_right"] = position[5]
            obs_dict["ang_joint6_right"] = position[6]

        if self.realsense_camera is not None:
            try:
                color_image = self.realsense_camera.read()
                # depth_map = self.realsense_camera.read_depth()
                obs_dict["head_camera"] = color_image
                # obs_dict["realsense_depth"] = depth_map
            except Exception as e:
                print(f"Error reading from RealSense camera: {e}")
                obs_dict["head_camera"] = None
                # obs_dict["realsense_depth"] = None
        else:
            head_msg = self.camera_node.head_camera_msg
            if head_msg is not None:
                img = self.camera_node.bridge.compressed_imgmsg_to_cv2(head_msg, "rgb8")
                obs_dict["head_camera"] = cv2.resize(img, (640, 360))
            else:
                obs_dict["head_camera"] = None

        if self.config.component_type == 1:

            left_msg = self.camera_node.left_camera_msg
            if left_msg is not None:
                img = self.camera_node.bridge.compressed_imgmsg_to_cv2(left_msg, "rgb8")
                obs_dict["wrist_left_camera"] = cv2.resize(img, (640, 360))
            else:
                obs_dict["wrist_left_camera"] = None
            gelsight_left_msg = self.camera_node.gelsight_left_msg
            if gelsight_left_msg is not None:
                img = self.camera_node.bridge.compressed_imgmsg_to_cv2(gelsight_left_msg, "rgb8")
                obs_dict["gelsight_left"] = cv2.resize(img, (320, 240))
            else:
                obs_dict["gelsight_left"] = None
        elif self.config.component_type == 2:
            right_msg = self.camera_node.right_camera_msg
            if right_msg is not None:
                img = self.camera_node.bridge.compressed_imgmsg_to_cv2(right_msg, "rgb8")
                obs_dict["wrist_right_camera"] = cv2.resize(img, (640, 360))
            else:
                obs_dict["wrist_right_camera"] = None
            gelsight_left_msg = self.camera_node.gelsight_left_msg
            if gelsight_left_msg is not None:
                img = self.camera_node.bridge.compressed_imgmsg_to_cv2(gelsight_left_msg, "rgb8")
                obs_dict["gelsight_left"] = cv2.resize(img, (320, 240))
            else:
                obs_dict["gelsight_left"] = None
        
        success, sensor_data = self.robot.get_force_sensor_data(self.config.component_type)
        if not success:
            print("Failed to get force sensor data.")
            sys.exit(1)
        if self.config.component_type == 1:
            obs_dict["fx_left"] = sensor_data[0]
            obs_dict["fy_left"] = sensor_data[1]
            obs_dict["fz_left"] = sensor_data[2]
            obs_dict["mx_left"] = sensor_data[3]
            obs_dict["my_left"] = sensor_data[4]
            obs_dict["mz_left"] = sensor_data[5]
        else:
            obs_dict["fx_right"] = sensor_data[0]
            obs_dict["fy_right"] = sensor_data[1]
            obs_dict["fz_right"] = sensor_data[2]
            obs_dict["mx_right"] = sensor_data[3]
            obs_dict["my_right"] = sensor_data[4]
            obs_dict["mz_right"] = sensor_data[5]

        return obs_dict
    

    def get_current_ft_and_pose(self,component_type):
        """
        获取当前六维力和姿态
        返回: ft (六维力), R (旋转矩阵)
        """
        # 获取六维力数据
        success_ft, sensor_data = self.robot.get_force_sensor_data(component_type)
        if not success_ft:
            return None, None
        
        # 获取TCP位姿 [x, y, z, qw, qx, qy, qz]
        success_pose, tcp_pose = self.robot.get_arm_position(component_type)
        if not success_pose:
            return None, None
        
        # 解析六维力数据 [fx, fy, fz, mx, my, mz]
        ft = np.array(sensor_data[:6], dtype=float)
        
        # 解析四元数 (注意顺序: qw, qx, qy, qz)
        quat = np.array([tcp_pose[3], tcp_pose[4], tcp_pose[5], tcp_pose[6]], dtype=float)
        
        # 转换为旋转矩阵 (世界坐标系到TCP坐标系，也就是到力传感器坐标系，因为旋转相同)
        R = quat_to_rot_matrix(quat)
        
        return ft, R
    
    def send_action(self, action: Any):
        # print(action)
        # Treat the task as failed if the force sensor readings exceed predefined thresholds.
        if self.config.mode == "teleop":
            self.safety = True
            if not all(
                key in action for key in ("delta_x", "delta_y", "delta_z", "delta_roll", "delta_pitch", "delta_yaw", "gripper", "reset")
            ):
                print(
                    f"Expected action keys 'delta_x', 'delta_y', 'delta_z', 'delta_roll', 'delta_pitch', 'delta_yaw', 'gripper', 'reset', got {list(action.keys())}"
                )

                T_C_TCP_target = self._get_current_tcp_pose()
                target_tcp_pos = T_C_TCP_target[:3, 3].tolist()
                target_tcp_euler = R.from_matrix(T_C_TCP_target[:3, :3]).as_euler("xyz", degrees=False).tolist()

                if self.config.component_type == 1:
                    return {
                        "ee_x_left": target_tcp_pos[0],
                        "ee_y_left": target_tcp_pos[1],
                        "ee_z_left": target_tcp_pos[2],
                        "ee_roll_left": target_tcp_euler[0],
                        "ee_pitch_left": target_tcp_euler[1],
                        "ee_yaw_left": target_tcp_euler[2],
                        "gripper_left": 0,
                    }
                else:
                    return {
                        "ee_x_right": target_tcp_pos[0],
                        "ee_y_right": target_tcp_pos[1],
                        "ee_z_right": target_tcp_pos[2],
                        "ee_roll_right": target_tcp_euler[0],
                        "ee_pitch_right": target_tcp_euler[1],
                        "ee_yaw_right": target_tcp_euler[2],
                        "gripper_right": 0,
                    }

            raw_translation = np.array([action["delta_y"], -action["delta_x"], action["delta_z"]])
            raw_rotation = np.array([action["delta_roll"], action["delta_pitch"], -action["delta_yaw"]])
            mapped_translation = mapping(raw_translation)
            mapped_rotation = mapping(raw_rotation)
            delta_translation = mapped_translation * self.config.max_translation_speed / self.config.loop_frequency
            delta_rotation_euler = mapped_rotation * self.config.max_rotation_speed / self.config.loop_frequency

            # --- Core Control Logic ---
            # 1. Calculate current TCP pose in base_link
            T_C_TCP_current = self._get_current_tcp_pose()
            T_B_TCP_current = self.T_B_C @ T_C_TCP_current

            # 2. Calculate target TCP pose in base_link by applying the delta
            current_t_TCP_B = T_B_TCP_current[:3, 3]
            current_R_TCP_B = R.from_matrix(T_B_TCP_current[:3, :3])

            target_t_TCP_B = current_t_TCP_B + delta_translation
            delta_R_B = R.from_euler("xyz", delta_rotation_euler, degrees=True)
            target_R_TCP_B = delta_R_B * current_R_TCP_B

            T_B_TCP_target = np.eye(4)
            T_B_TCP_target[:3, :3] = target_R_TCP_B.as_matrix()
            T_B_TCP_target[:3, 3] = target_t_TCP_B

            # 3. Calculate the required target EE pose in chest_link for the API
            T_B_EE_target = T_B_TCP_target @ self.T_TCP_EE
            T_C_EE_target = self.T_B_C_inv @ T_B_EE_target
            target_pose = matrix_to_pose(T_C_EE_target)

            # target_gripper = 0.1 if action["gripper"] == 1 else 0.005
            # target_gripper = 0.1 if action["gripper"] == 1 else 0.003
            # target_gripper = 0.1 if action["gripper"] == 1 else 0.025 #gear
            target_gripper = 0.1 if action["gripper"] == 1 else 0.007 # usb_0109
            # target_gripper = 0.05 if action["gripper"] == 1 else 0.02   # vga_0120

            # target_gripper = 0.1 if action["gripper"] == 1 else 0.00 # peel,flip box

            # target_gripper = 0.06 if action["gripper"] == 1 else 0.025 # wiping

            

            T_C_TCP_target = T_C_EE_target @ self.T_EE_TCP
            target_tcp_pos = T_C_TCP_target[:3, 3].tolist()
            target_tcp_euler = R.from_matrix(T_C_TCP_target[:3, :3]).as_euler("xyz", degrees=False).tolist()

            # print("current_tcp_pos:", self.robot.get_arm_end_pose(self.config.component_type))
            # print("target_tcp_pos:", target_pose)
            if action["reset"]:
                print("Resetting to original position.")
                ##left arm
                component_type  = 1 #left arm
                # reset_angles = [1.2250006198883057, 2.348515510559082, -1.5392333269119263, -1.4518507719039917, -0.015787184238433838, 1.5599491596221924, 0.09369171410799026]
                # reset_angles =  [1.3078030347824097, 1.490138292312622, -1.2306827306747437, -1.7549059391021729, 0.04632753133773804, 1.1601324081420898, 2.0945241451263428]
                # reset_angles = [-0.6251976490020752, 1.4073244333267212, 0.5960949063301086, -1.3209707736968994, -0.27982765436172485, 1.3552824258804321, 2.640340566635132]
                # reset_angles = [-0.5651652216911316, 1.5408828258514404, 0.5173829197883606, -1.469327688217163, -0.05862027406692505, 1.2846717834472656, 0.9015892148017883]
                # reset_angles= [-0.6301506161689758, 1.578076958656311, 0.7136977314949036, -1.7657575607299805, 0.0895422101020813, 1.1433905363082886, 2.1298742294311523] # vga_0120

                reset_angles = [-0.7670482993125916, 1.5260897874832153, 0.6312060952186584, -1.8686333894729614, 0.10213488340377808, 1.3968100547790527, 0.4612577557563782] # usb 0109, gear 

                # reset_angles = [-0.7643579840660095, 2.18076753616333, 1.188486099243164, -2.4014360904693604, 0.03473740816116333, 0.6979250907897949, 0.4213462173938751] # wiping
                
                # reset_angles = [-0.7824567556381226, 1.4830493927001953, 0.46241217851638794, -1.6853148937225342, 0.21539145708084106, 1.6139951944351196, 0.6575676798820496] # peel

                # reset_angles = [-0.62510976490020752, 1.4073244333267212, 0.5960949063301086, -1.3209707736968994, -0.27982765436172485, 1.3552824258804321, 2.640340566635132]  # flip box

                # reset_angles = [ -0.7433114647865295, 1.643595814704895, 0.6579928994178772, -1.8570363521575928, 0.02507418394088745, 1.3159886598587036, 0.5255743861198425]


                self.max_force = 0
                
                current_angles = self.robot.get_arm_servo_angle(1)[-1]
                target_angles = reset_angles
    
                speed = 0.1
                acc = 0
                wait = 1
                # Generate interpolation angle sequence
                num_steps = 500
                all_steps = np.linspace(current_angles, target_angles, num_steps)

                for i, angles in enumerate(all_steps):
                    self.robot.set_arm_servo_angle_j(component_type, angles.tolist(), speed, acc, wait)
                print(f" get_arm_servo_angle: {reset_angles}")
                self.robot.set_gripper_position(self.config.component_type, 0.005)
            else:
                self.robot.set_arm_end_pose(self.config.component_type, target_pose)
                self.robot.set_gripper_position(self.config.component_type, target_gripper)

            if self.config.component_type == 1:
                return {
                    "ee_x_left": target_tcp_pos[0],
                    "ee_y_left": target_tcp_pos[1],
                    "ee_z_left": target_tcp_pos[2],
                    "ee_roll_left": target_tcp_euler[0],
                    "ee_pitch_left": target_tcp_euler[1],
                    "ee_yaw_left": target_tcp_euler[2],
                    "gripper_left": target_gripper,
                }
            else:
                return {
                    "ee_x_right": target_tcp_pos[0],
                    "ee_y_right": target_tcp_pos[1],
                    "ee_z_right": target_tcp_pos[2],
                    "ee_roll_right": target_tcp_euler[0],
                    "ee_pitch_right": target_tcp_euler[1],
                    "ee_yaw_right": target_tcp_euler[2],
                    "gripper_right": target_gripper,
                }

        if self.config.mode == "action":
            if not self.safety:
                print("Force limit exceeded!!!")
                return action
            cur_force = self.get_calibrated_force(self.config.component_type)
            safe = self.check_safety(cur_force)
            self.safety = safe
        
            if self.config.component_type == 1:
                target_tcp_pos = np.array([action["ee_x_left"], action["ee_y_left"], action["ee_z_left"]])
                target_tcp_euler = np.array([action["ee_roll_left"], action["ee_pitch_left"], action["ee_yaw_left"]])
                target_gripper = action["gripper_left"]
                # target_gripper = action["gripper_left"] if action["gripper_left"] > 0.03 else 0.025 # gear

            else:
                target_tcp_pos = np.array([action["ee_x_right"], action["ee_y_right"], action["ee_z_right"]])
                target_tcp_euler = np.array([action["ee_roll_right"], action["ee_pitch_right"], action["ee_yaw_right"]])
                target_gripper = action["gripper_right"]

            T_C_TCP_target = np.eye(4)
            T_C_TCP_target[:3, 3] = target_tcp_pos
            T_C_TCP_target[:3, :3] = R.from_euler("xyz", target_tcp_euler, degrees=False).as_matrix()

            T_C_EE_target = T_C_TCP_target @ self.T_TCP_EE
            target_pose = matrix_to_pose(T_C_EE_target)

            current_tcp_pose = self._get_current_tcp_pose()

            if np.linalg.norm(target_tcp_pos - current_tcp_pose[:3, 3]) < 0.02:
                self.robot.set_arm_end_pose(self.config.component_type, target_pose)
                self.robot.set_gripper_position(self.config.component_type, target_gripper)
            else:
                print("Target pose is too far from current pose. Ignoring command.")

            return action
        return None

    def check_safety(self, cur_force):
        

        # Consider the task failed if the force along any axis exceeds its predefined threshold.
        fx, fy, fz,_,_,_ = cur_force
        force = math.sqrt(fx**2 + fy**2 + fz**2)
        if force > self.max_force:  
            self.max_force  = force
        print("Current force: ", force, "Max force: ", self.max_force)
        if abs(force) > self.config.force_limit:
            return False
        return True
        
        
    def _get_current_tcp_pose(self):
        success, current_ee_pose = self.robot.get_arm_end_pose(self.config.component_type)
        if not success:
            print("Failed to get current end-effector pose.")
            sys.exit(1)

        T_C_EE = pose_to_matrix(current_ee_pose)
        T_C_TCP = T_C_EE @ self.T_EE_TCP

        return T_C_TCP

    def _get_current_joint(self):
        success, current_joints = self.robot.get_arm_servo_angle(self.config.component_type)
        if not success:
            print("Failed to get current joint angle.")
            sys.exit(1)
        return current_joints

    def send_record_signal(self, is_recording: bool):
        if self.record_publisher is None:
            print("Record publisher not initialized.")
            return

        msg = JointState()
        msg.position = [1.0 if is_recording else 0.0]
        self.record_publisher.publish(msg)
        self.camera_node.get_logger().info(f"Published record signal: {is_recording}")

    def get_calibrated_force(self, component_type):
        """Replaced Chinese method name."""
        if self.calib is None:
            print("Warning: No calibration loaded.")
            return np.zeros(6)
            
        ft, R = self.get_current_ft_and_pose(component_type)
        ft_sensor = self.calib.compensate_ft(ft,R)
        R_sensor_to_world = R.T  # R is world_to_sensor
        f_world = R_sensor_to_world @ ft_sensor[:3]
        tau_world = R_sensor_to_world @ ft_sensor[3:]
        ft_world = np.concatenate([f_world, tau_world])
        # print(f"Current calibrated force: {ft_world}")
        return ft_world
    
class Corenetic_joint(Corenetic):    
    def _cameras_ft(self) -> dict[str, tuple]:
        cam_ft = {}
        for cam_key, cam in self.cameras.items():
            if not "gelsight" in cam_key:
                cam_ft[cam_key] = (cam.height, cam.width, cam.channels)
        return cam_ft

    @property
    def _state_ft(self) -> dict[str, type]:
        if self.config.component_type == 1:
            return {
                "ang_joint0_left": float,
                "ang_joint1_left": float,
                "ang_joint2_left": float,
                "ang_joint3_left": float,
                "ang_joint4_left": float,
                "ang_joint5_left": float,
                "ang_joint6_left": float,
                "gripper_left": float,
            }
        elif self.config.component_type == 2:
            return {
                "ang_joint0_right": float,
                "ang_joint1_right": float,
                "ang_joint2_right": float,
                "ang_joint3_right": float,
                "ang_joint4_right": float,
                "ang_joint5_right": float,
                "ang_joint6_right": float,
                "gripper_right": float,
            }
        
    @property
    def _action_ft(self) -> dict[str, type]:
        if self.config.component_type == 1:
            return dict.fromkeys(
                (
                    "ang_joint0_left",
                    "ang_joint1_left",
                    "ang_joint2_left",
                    "ang_joint3_left",
                    "ang_joint4_left",
                    "ang_joint5_left",
                    "ang_joint6_left",
                    "gripper_left",
                ),
                float,
            )
        else:
            return dict.fromkeys(
                (
                    "ang_joint0_right",
                    "ang_joint1_right",
                    "ang_joint2_right",
                    "ang_joint3_right",
                    "ang_joint4_right",
                    "ang_joint5_right",
                    "ang_joint6_right",
                    "gripper_right",
                ),
                float,
            )
        

    def send_action(self, action: Any):
        if self.config.mode == "teleop":
           raise NotImplementedError("Teleop mode is not supported for joint control.")

        if self.config.mode == "action":
            if self.config.component_type == 1:
                target_joint = np.array([  
                    action["ang_joint0_left"],
                    action["ang_joint1_left"],
                    action["ang_joint2_left"],
                    action["ang_joint3_left"],
                    action["ang_joint4_left"],
                    action["ang_joint5_left"],
                    action["ang_joint6_left"],
                ])
                target_gripper =  action["gripper_left"]
            else:
                target_joint = np.array([  
                    action["ang_joint0_right"],
                    action["ang_joint1_right"],
                    action["ang_joint2_right"],
                    action["ang_joint3_right"],
                    action["ang_joint4_right"],
                    action["ang_joint5_right"],
                    action["ang_joint6_right"],
                ])
                target_gripper =  action["gripper_right"]
               
            current_joints = self._get_current_joint()
            if np.all(np.abs(target_joint - current_joints) < 0.1):
                self.robot.set_arm_servo_angle_j(self.config.component_type, target_joint.tolist(), 0.1,0.,False)
                self.robot.set_gripper_position(self.config.component_type, target_gripper)
            else:
                print("Target joint angle is too far from current pose. Ignoring command.")
                steps = 500
                joint_path = np.linspace(current_joints, target_joint, steps)
                for i in range(steps):
                    self.robot.set_arm_servo_angle_j(self.config.component_type, joint_path[i].tolist(), 0.1,0.,False)
                self.robot.set_gripper_position(self.config.component_type, target_gripper)
            return action
        return None
    
   
          
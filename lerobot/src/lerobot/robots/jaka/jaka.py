import importlib
import logging
import time
from functools import cached_property
from typing import Any

import numpy as np

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from lerobot.robots.robot import Robot

from .config_jaka import JakaConfig


ABS  = 0

FORCE_SENSOR_FEATURES = {
    "force_x": float,
    "force_y": float,
    "force_z": float,
    "torque_x": float,
    "torque_y": float,
    "torque_z": float,
}

def apply_deadzone(value,threshold):
    return 0.0 if abs(value) < threshold else value

class Jaka(Robot):
    config_class = JakaConfig
    name = "jaka"

    def __init__(self, config: JakaConfig):
        super().__init__(config)
        self.config = config
        self.robot_type = self.name
        self.robot = None
        self.logs: dict[str, float] = {}
        self.cameras = make_cameras_from_configs(config.cameras)
        self.cur_tcp = None
        self.last_pose = None
        self._last_commanded_pose = None
        self._servo_enabled = False
        self._last_gripper_width = None

    @property
    def _state_ft(self) -> dict[str, type]:
        state_ft = {
            "tcp_x": float,
            "tcp_y": float,
            "tcp_z": float,
            "tcp_rx": float,
            "tcp_ry": float,
            "tcp_rz": float,
            "gripper": float,
        }
        if self.config.enable_force_sensor:
            state_ft.update(FORCE_SENSOR_FEATURES)
        return state_ft

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        features = {}
        for cam, camera in self.cameras.items():
            features[cam] = (self.config.cameras[cam].height, self.config.cameras[cam].width, 3)
            if getattr(camera, "use_depth", False):
                features[f"{cam}_depth"] = (self.config.cameras[cam].height, self.config.cameras[cam].width, 3)
        return features

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._state_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return {
            "tcp_x": float,
            "tcp_y": float,
            "tcp_z": float,
            "tcp_rx": float,
            "tcp_ry": float,
            "tcp_rz": float,
            "gripper": float,
        }

    @property
    def is_connected(self) -> bool:
        return self.robot is not None and all(cam.is_connected for cam in self.cameras.values())

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected")
        import jkrc  
        self.robot = jkrc.RC(self.config.robot_ip)
        ret = self.robot.login()#登录  
        self.robot.enable_robot()
        if self.config.enable_servo_mode:
            self._set_servo_move_enabled(True)  

        if self.config.enable_force_sensor:
            ret = self.robot.set_torque_sensor_mode(self.config.force_sensor_mode)
            if ret is not None:
                errcode = ret[0] if isinstance(ret, (tuple, list)) else ret
                if errcode != 0:
                    logging.warning("Failed to set JAKA torque sensor mode: %s", ret)
        for cam in self.cameras.values():
            cam.connect()

    def disconnect(self) -> None:
        if not self.is_connected:
            raise DeviceNotConnectedError(
                "Jaka is not connected. You need to run `robot.connect()` before `disconnect()`."
            )
        for cam in self.cameras.values():
            cam.disconnect()
            
        self._set_servo_move_enabled(False)  
        self.robot.logout()  #登出  

        self.robot = None
        self._servo_enabled = False
        self._last_gripper_width = None

    def configure(self) -> None:
        pass

    def calibrate(self) -> None:
        pass

    def set_servo_mode(self, enabled: bool) -> None:
        self._set_servo_move_enabled(enabled)

    def _set_servo_move_enabled(self, enabled: bool) -> None:
        if self._servo_enabled == enabled:
            return
        self.robot.servo_move_enable(enabled)
        self._servo_enabled = enabled

    def set_gripper_width(self,width):
        if self._last_gripper_width == width:
            return
        IO_EXTEND = 2   #扩展IO
        self.robot.set_analog_output(iotype = IO_EXTEND,index = 3,value = width)
        self._last_gripper_width = width
        
    def get_gripper_width(self):
        IO_EXTEND = 2   #扩展IO
        ret = self.robot.get_analog_output(iotype = IO_EXTEND,index = 3)
        return ret[1]

    def get_force_sensor_data(self) -> dict[str, float]:
        ret = self.robot.get_torque_sensor_data(self.config.force_sensor_type)
        if ret[0] != 0:
            raise ValueError("Failed to read JAKA torque sensor data")
        else:
            force_data = ret[1][2]
        force_bias = self.config.force_sensor_bias
        if len(force_bias) != 6:
            raise ValueError(f"JAKA force_sensor_bias must have 6 values, got {len(force_bias)}")

        return {
            "force_x": float(force_data[0] - force_bias[0]),
            "force_y": float(force_data[1] - force_bias[1]),
            "force_z": float(force_data[2] - force_bias[2]),
            "torque_x": float(force_data[3] - force_bias[3]),
            "torque_y": float(force_data[4] - force_bias[4]),
            "torque_z": float(force_data[5] - force_bias[5]),
        }

    def get_observation(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(
                "Jaka is not connected. You need to run `robot.connect()` before `get_observation()`."
            )
        self.cur_tcp = np.array(self._get_tcp_position(), dtype=float)
        tcp = self.cur_tcp
        gripper = self.get_gripper_width()
        obs_dict = {
            "tcp_x": float(tcp[0]),
            "tcp_y": float(tcp[1]),
            "tcp_z": float(tcp[2]),
            "tcp_rx": float(tcp[3]),
            "tcp_ry": float(tcp[4]),
            "tcp_rz": float(tcp[5]),
            "gripper": float(gripper),
        }
        if self.config.enable_force_sensor:
            obs_dict.update(self.get_force_sensor_data())
        for cam_key, cam in self.cameras.items():
            obs_dict[cam_key] = cam.async_read()
            if getattr(cam, "use_depth", False):
                obs_dict[f"{cam_key}_depth"] = cam.async_read_depth_rgb()
        return obs_dict

    def _get_tcp_position(self) -> list[float]:
        ret = self.robot.get_tcp_position()
        if ret[0] != 0:
            raise RuntimeError(f"get_tcp_position failed: {ret}")
        return list(ret[1])

    def _is_safe_step(self, start_pose: np.ndarray, target_pose: np.ndarray) -> bool:
        max_translation = self.config.max_step_translation_mm
        if max_translation <= 0:
            return True

        step_mm = np.linalg.norm(target_pose[:3] - start_pose[:3])
        if step_mm > max_translation:
            logging.warning("JAKA step too large (%.2f mm > %.2f mm), skip servo_p", step_mm, max_translation)
            return False
        return True

    def _reset_to_joint_position(self) -> dict[str, Any]:
        self._set_servo_move_enabled(False)
        ret = self.robot.joint_move(self.config.reset_joint_pos, ABS, True, self.config.reset_joint_speed)
        if ret is not None:
            errcode = ret[0] if isinstance(ret, (tuple, list)) else ret
            if errcode != 0:
                print("joint_move reset error:", ret)

        target_pose = self._get_tcp_position()
        self.last_pose = target_pose.copy()
        gripper_width = self._last_gripper_width
        if gripper_width is None:
            gripper_width = self.get_gripper_width()

        return {
            "tcp_x": float(target_pose[0]),
            "tcp_y": float(target_pose[1]),
            "tcp_z": float(target_pose[2]),
            "tcp_rx": float(target_pose[3]),
            "tcp_ry": float(target_pose[4]),
            "tcp_rz": float(target_pose[5]),
            "gripper": float(gripper_width),
        }
        
    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:

        if self.config.mode == "teleop":
            if action.get("reset", False):
                return self._reset_to_joint_position()

            timing_start = time.perf_counter()
            delta_pose = np.array(
                [
                    action.get("delta_x", 0.0),
                    action.get("delta_y", 0.0),
                    action.get("delta_z", 0.0),
                    action.get("delta_roll", 0.0),
                    action.get("delta_pitch", 0.0),
                    action.get("delta_yaw", 0.0),
                ],
                dtype=float,
            )
            
            for i in range(3):
                delta_pose[i] = apply_deadzone(delta_pose[i], self.config.deadzone_threshold)

            # print(delta_pose)
            if self.config.lock_rotation:
                # delta_pose[3:] = 0.0 # 不允许旋转
                delta_pose[3:5] = 0.0 # 允许绕 z 轴旋转
                
            is_zero_input = all(v == 0.0 for v in delta_pose)
            timing_input = time.perf_counter()

            if self.last_pose is None:
                self.last_pose = self.robot.get_tcp_position()[1]
            timing_get_tcp = time.perf_counter()

            should_send = True
            
            if is_zero_input:
                self._set_servo_move_enabled(False)  
                timing_servo_enable = time.perf_counter()
                should_send = False
                target_pose = self.last_pose.copy()
                timing_plan = time.perf_counter()
            else:
                self._set_servo_move_enabled(True)  
                timing_servo_enable = time.perf_counter()
                start_pose = self.last_pose.copy()
                target_pose = start_pose.copy()
                target_pose = target_pose + delta_pose
                if self._is_safe_step(start_pose, target_pose):
                    self.last_pose = target_pose.copy()
                else:
                    target_pose = self.last_pose.copy()
                    print("Warning: JAKA step too large, skip servo_p")
                    should_send = False
                timing_plan = time.perf_counter()

            if should_send:
                ret = self.robot.servo_p(target_pose, ABS, self.config.step_num)
                if ret[0] != 0:
                    print("servo_p error:", ret)
            timing_servo_p = time.perf_counter()

            gripper =  action.get("gripper", 1.0)
            gripper_width = self.config.close_gripper_width if gripper < 0.5 else self.config.open_gripper_width
            self.set_gripper_width(gripper_width)
            timing_gripper = time.perf_counter()

            # print(
            #     "send_action timing ms: "
            #     f"input={(timing_input - timing_start) * 1000:.2f}, "
            #     f"get_tcp={(timing_get_tcp - timing_input) * 1000:.2f}, "
            #     f"servo_enable={(timing_servo_enable - timing_get_tcp) * 1000:.2f}, "
            #     f"plan={(timing_plan - timing_servo_enable) * 1000:.2f}, "
            #     f"servo_p={(timing_servo_p - timing_plan) * 1000:.2f}, "
            #     f"gripper={(timing_gripper - timing_servo_p) * 1000:.2f}, "
            #     f"total={(timing_gripper - timing_start) * 1000:.2f}"
            # )

            sent_action = {
                "tcp_x": float(target_pose[0]),
                "tcp_y": float(target_pose[1]),
                "tcp_z": float(target_pose[2]),
                "tcp_rx": float(target_pose[3]),
                "tcp_ry": float(target_pose[4]),
                "tcp_rz": float(target_pose[5]),
                "gripper": float(gripper_width),
            }
            
            return sent_action
        elif self.config.mode == "action":
            if self.last_pose is None:
                self.last_pose = self.robot.get_tcp_position()[1]
            target_pose = np.array([
                action["tcp_x"], 
                action["tcp_y"], 
                action["tcp_z"],
                action["tcp_rx"],
                action["tcp_ry"],
                action["tcp_rz"]
                ])
            target_pose[3:5] = self.last_pose[3:5] # 旋转不能动
            gripper_width = self.get_gripper_width()
            target_gripper = action["gripper"]
            if self._is_safe_step(self.last_pose, target_pose):
                self._set_servo_move_enabled(True)
                ret = self.robot.servo_p(target_pose, ABS, self.config.step_num)
                if target_gripper < 100:
                    self.set_gripper_width(self.config.close_gripper_width)
                elif target_gripper > 500:
                    self.set_gripper_width(self.config.open_gripper_width)
                if ret[0] != 0:
                    print("servo_p error:", ret)
                self.last_pose = target_pose
            else:
                print("Warning: JAKA step too large, skip servo_p")
                target_pose = self.last_pose.copy()
            sent_action = {
                "tcp_x": float(target_pose[0]),
                "tcp_y": float(target_pose[1]),
                "tcp_z": float(target_pose[2]),
                "tcp_rx": float(target_pose[3]),
                "tcp_ry": float(target_pose[4]),
                "tcp_rz": float(target_pose[5]),
                "gripper": float(target_gripper),
            }
            return sent_action
        
        raise ValueError(
            f"Unsupported JAKA mode {self.config.mode!r}. "
            "Use 'teleop' for SpaceMouse delta actions or 'action' for absolute TCP actions."
        )
        

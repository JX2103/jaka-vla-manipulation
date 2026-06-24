from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig
from lerobot.cameras.realsense import RealSenseCameraConfig
from lerobot.robots.config import RobotConfig


@RobotConfig.register_subclass("jaka")
@dataclass(kw_only=True)
class JakaConfig(RobotConfig):
    mode: str = None
    robot_ip: str = "<your-robot-ip>"
    cameras: dict[str, CameraConfig] = field(
        default_factory=lambda: {
            "front": RealSenseCameraConfig(
                serial_number_or_name="<your-camera-serial>",
                fps=30,
                width=640,
                height=480,
                use_depth=True,
                depth_rgb_min_mm=150,
                depth_rgb_max_mm=1200,
            )
        }
    )
    # cameras: dict[str, CameraConfig] = field(default_factory=dict)
    gripper_open_value: float = 700.0
    gripper_close_value: float = 200.0
    enable_servo_mode: bool = True
    enable_force_sensor: bool = True
    force_sensor_mode: int = 1
    force_sensor_type: int = 1
    force_sensor_bias: list[float] = field(
        default_factory=lambda: [
            -6.10000002384186,
            -4.121999931335449,
            12.299999999999999,
            -0.19999999999999993,
            0.8000000014901159,
            -0.10000000298023222,
        ]
    )
    lock_rotation: bool = True
    reset_joint_pos: list[float] = field(
        default_factory=lambda: [
            -1.4781869999701784,
            1.796525775868359,
            1.9660250270228825,
            0.9772905958706193,
            -1.5852704278683374,
            -0.672339299378224,
        ]
    )
    reset_joint_speed: float = 0.2
    max_step_translation_mm: float = 5.0

    # 伺服参数
    do_info = [0, 0, 1]
    step_num = 1
    servo_fps: float = 100.0
    action_stale_timeout_s: float = 0.2
    servo_overrun_warn_s: float = 0.015
    
    open_gripper_width = 700.0
    close_gripper_width = 15.0
    
    deadzone_threshold = 0.03 # 遥操时的死区阈值
    
    
    

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig
from lerobot.cameras.realsense import RealSenseCameraConfig
from typing import Optional

from ..config import RobotConfig


@RobotConfig.register_subclass("corenetic")
@dataclass
class CoreneticConfig(RobotConfig):
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    # Example configuration for RealSense L515 camera
    # Replace "YOUR_L515_SERIAL_NUMBER" with the actual serial number of your camera.
    # You can adjust fps, width, height, and use_depth as needed.
    # realsense_camera_config: Optional[RealSenseCameraConfig] = None 
    realsense_camera_config: Optional[RealSenseCameraConfig] = RealSenseCameraConfig(
        serial_number_or_name="Intel RealSense L515",
        fps=30,
        width=640,
        height=360,
        use_depth=False,
    )

    calibration_dir: str = ""

    record_gelsight = True
    robot_ip: str = "192.168.11.3:50051"
    component_type: int = 1  # 1表示左臂，2表示右臂
    base_frame: str = "base_link"
    chest_frame: str = "chest_link"
    loop_frequency: float = 30.0  # Hz
    max_translation_speed: float = 0.2  # m/s
    max_rotation_speed: float = 20  # degrees/s

    mode: str = None
    calibration_file: str = "ft_calib_result.npz"
    force_limit: float | None = 25
    gripper_positions: list[float] = field(default_factory=lambda: [0.0, 0.02, 0.1])  # List of gripper positions to cycle through
        

@RobotConfig.register_subclass("corenetic_joint")
@dataclass
class CoreneticConfig_joint(CoreneticConfig):
    ...
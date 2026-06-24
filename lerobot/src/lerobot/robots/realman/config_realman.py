from dataclasses import dataclass, field

from lerobot.common.cameras.configs import CameraConfig
from lerobot.common.cameras.opencv.configuration_opencv import OpenCVCameraConfig

from ..config import RobotConfig


@RobotConfig.register_subclass("realman")
@dataclass
class RealmanRobotConfig(RobotConfig):
    # TODO: Add specific configuration parameters for Realman here
    ip: str = "192.168.124.18"
    port: int = 8080
    level: int = 3
    mode: int = 2

    cameras: dict[str, CameraConfig] = field(
        default_factory=lambda: {
            "exterior_image_1_left": OpenCVCameraConfig(camera_index="/dev/video6", fps=30, width=640, height=480),
            "wrist_image_left": OpenCVCameraConfig(camera_index="/dev/video12", fps=30, width=640, height=480),
        }
    )
    tele_mode: str = None

    calibration_dir: str = ""

#!/usr/bin/env python

from dataclasses import dataclass

from ..config import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("jaka_keyboard")
@dataclass
class JakaKeyboardTeleopConfig(TeleoperatorConfig):
    x_step: float = 1
    y_step: float = 1
    z_step: float = 1
    yaw_step: float = 0.01

    left_key: str = "a"
    right_key: str = "d"
    forward_key: str = "w"
    backward_key: str = "s"
    up_key: str = "i"
    down_key: str = "k"
    yaw_positive_key: str = "j"
    yaw_negative_key: str = "l"
    gripper_key: str = "f"
    reset_key: str = "r"

    def __post_init__(self):
        for attr in (
            "left_key",
            "right_key",
            "forward_key",
            "backward_key",
            "up_key",
            "down_key",
            "yaw_positive_key",
            "yaw_negative_key",
            "gripper_key",
            "reset_key",
        ):
            setattr(self, attr, getattr(self, attr).lower())

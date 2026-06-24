#!/usr/bin/env python

import threading
import time
from typing import Any

from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..teleoperator import Teleoperator
from .configuration_jaka_keyboard import JakaKeyboardTeleopConfig


class JakaKeyboardTeleop(Teleoperator):
    """Keyboard teleoperator that emits JAKA TCP delta actions."""

    config_class = JakaKeyboardTeleopConfig
    name = "jaka_keyboard"

    def __init__(self, config: JakaKeyboardTeleopConfig):
        super().__init__(config)
        self.config = config
        self.robot_type = config.type
        self.listener = None
        self.pressed_keys: set[str] = set()
        self.lock = threading.Lock()
        self.gripper_state = 1.0
        self.reset_requested = False
        self.stop_requested = False
        self.logs = {}

    @property
    def action_features(self) -> dict:
        return {
            "delta_x": float,
            "delta_y": float,
            "delta_z": float,
            "delta_roll": float,
            "delta_pitch": float,
            "delta_yaw": float,
            "gripper": float,
            "reset": float,
        }

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self.listener is not None and self.listener.is_alive()

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError("JakaKeyboardTeleop is already connected.")

        try:
            from pynput import keyboard
        except ImportError as exc:
            raise RuntimeError("Please install keyboard support with `python -m pip install pynput`.") from exc

        def on_press(key):
            if key == keyboard.Key.esc:
                self.stop_requested = True
                return False

            key_char = self._key_to_char(key)
            if key_char is None:
                return None

            with self.lock:
                if key_char == self.config.gripper_key and key_char not in self.pressed_keys:
                    self.gripper_state = 0.0 if self.gripper_state >= 0.5 else 1.0
                elif key_char == self.config.reset_key and key_char not in self.pressed_keys:
                    self.reset_requested = True
                self.pressed_keys.add(key_char)
            return None

        def on_release(key):
            key_char = self._key_to_char(key)
            if key_char is None:
                return None
            with self.lock:
                self.pressed_keys.discard(key_char)
            return None

        self.listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self.listener.start()
        print(
            "JAKA keyboard teleop controls: "
            "W/S forward/back, A/D left/right, I/K up/down, J/L yaw, G gripper, R reset, Esc quit."
        )

    def disconnect(self) -> None:
        if self.listener is None:
            raise DeviceNotConnectedError(
                "JakaKeyboardTeleop is not connected. You need to run `connect()` before `disconnect()`."
            )
        if self.listener.is_alive():
            self.listener.stop()

    def configure(self):
        pass

    def calibrate(self) -> None:
        pass

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        pass

    @staticmethod
    def _key_to_char(key) -> str | None:
        if not hasattr(key, "char") or key.char is None:
            return None
        return key.char.lower()

    def get_action(self) -> dict[str, Any]:
        before_read_t = time.perf_counter()
        if self.stop_requested:
            raise KeyboardInterrupt
        if not self.is_connected:
            raise DeviceNotConnectedError(
                "JakaKeyboardTeleop is not connected. You need to run `connect()` before `get_action()`."
            )

        cfg = self.config
        with self.lock:
            keys = set(self.pressed_keys)
            reset = self.reset_requested
            self.reset_requested = False
            gripper = self.gripper_state

        delta_x = 0.0
        delta_y = 0.0
        delta_z = 0.0
        delta_yaw = 0.0

        if cfg.left_key in keys:
            delta_x -= cfg.x_step
        if cfg.right_key in keys:
            delta_x += cfg.x_step
        if cfg.forward_key in keys:
            delta_y += cfg.y_step
        if cfg.backward_key in keys:
            delta_y -= cfg.y_step
        if cfg.up_key in keys:
            delta_z += cfg.z_step
        if cfg.down_key in keys:
            delta_z -= cfg.z_step
        if cfg.yaw_positive_key in keys:
            delta_yaw += cfg.yaw_step
        if cfg.yaw_negative_key in keys:
            delta_yaw -= cfg.yaw_step

        self.logs["read_pos_dt_s"] = time.perf_counter() - before_read_t
        return {
            "delta_x": delta_x,
            "delta_y": delta_y,
            "delta_z": delta_z,
            "delta_roll": 0.0,
            "delta_pitch": 0.0,
            "delta_yaw": delta_yaw,
            "gripper": gripper,
            "reset": reset,
        }

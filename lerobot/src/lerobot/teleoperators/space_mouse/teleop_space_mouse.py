import threading
import time
from typing import Any

from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..teleoperator import Teleoperator
from .configuration_space_mouse import SpaceMouseTeleopConfig


class SpaceMouseReader(threading.Thread):
    """A dedicated thread to read Space Mouse data continuously."""

    MAX_DRAIN_READS = 64
    READ_SLEEP_S = 0.001

    def __init__(self, pyspacemouse):
        super().__init__()
        self.daemon = True
        self.pyspacemouse = pyspacemouse
        self.running = False
        self.state = None
        self.lock = threading.Lock()

    def run(self):
        self.running = True
        while self.running:
            state = self._read_latest()
            with self.lock:
                self.state = state
            time.sleep(self.READ_SLEEP_S)

    def _read_latest(self):
        state = self.pyspacemouse.read()
        last_t = getattr(state, "t", None)

        for _ in range(self.MAX_DRAIN_READS - 1):
            next_state = self.pyspacemouse.read()
            next_t = getattr(next_state, "t", None)
            if next_t == last_t:
                break
            state = next_state
            last_t = next_t

        return state

    def get_state(self):
        with self.lock:
            return self.state

    def stop(self):
        self.running = False


class SpaceMouseTeleop(Teleoperator):
    config_class = SpaceMouseTeleopConfig
    name = "space_mouse"

    def __init__(self, config: SpaceMouseTeleopConfig):
        super().__init__(config)
        self.config = config
        self.robot_type = config.type
        self.thread_reader = None
        self.gripper_state = 0  # 1 for open, 0 for close
        self.last_button_state = 0
        self.last_reset_button_state = 0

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
        return self.thread_reader is not None and self.thread_reader.is_alive()

    @property
    def is_calibrated(self) -> bool:
        pass

    def configure(self):
        pass

    def calibrate(self) -> None:
        pass

    def connect(self) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError("SpaceMouseTeleop is already connected.")
        try:
            import pyspacemouse
        except OSError as exc:
            raise RuntimeError(
                "Failed to load SpaceMouse HID backend on Windows. Install hidapi with "
                "`python -m pip install hidapi` and make sure hidapi.dll is on PATH. "
                "If you want to use keyboard teleoperation instead, set `--teleop.type=jaka_keyboard`."
            ) from exc
        except ImportError as exc:
            raise RuntimeError(
                "Please install SpaceMouse support with `python -m pip install pyspacemouse`. "
                "If you want to use keyboard teleoperation instead, set `--teleop.type=jaka_keyboard`."
            ) from exc

        if not pyspacemouse.open():
            raise RuntimeError(
                "Could not connect to SpaceMouse. If you want to use keyboard teleoperation instead, "
                "set `--teleop.type=jaka_keyboard`."
            )
        self.thread_reader = SpaceMouseReader(pyspacemouse)
        self.thread_reader.start()

    def disconnect(self) -> None:
        if not self.is_connected:
            raise DeviceNotConnectedError(
                "SpaceMouseTeleop is not connected. You need to run `robot.connect()` before `disconnect()`."
            )
        if self.thread_reader is not None:
            self.thread_reader.stop()
            self.thread_reader.join()

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        pass

    def apply_deadzone(self, value: float) -> float:
        return 0.0 if abs(value) < self.config.deadzone else value

    def get_action(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(
                "SpaceMouseTeleop is not connected. You need to run `robot.connect()` before `get_action()`."
            )
        state = self.thread_reader.get_state()
        if state is None:
            return {}
        if state.buttons[0] and not self.last_button_state:
            self.gripper_state = 0 if self.gripper_state == 1 else 1
        self.last_button_state = state.buttons[0]
        reset_button_state = state.buttons[1]
        reset = bool(reset_button_state and not self.last_reset_button_state)
        self.last_reset_button_state = reset_button_state

        cfg = self.config
        delta_roll = 0.0 if cfg.lock_rotation else self.apply_deadzone(state.roll) * cfg.scale_roll
        delta_pitch = 0.0 if cfg.lock_rotation else self.apply_deadzone(state.pitch) * cfg.scale_pitch
        delta_yaw = 0.0 if cfg.lock_rotation else self.apply_deadzone(state.yaw) * cfg.scale_yaw

        return {
            "delta_x": self.apply_deadzone(state.x) * cfg.scale_x,
            "delta_y": self.apply_deadzone(state.y) * cfg.scale_y,
            "delta_z": self.apply_deadzone(state.z) * cfg.scale_z,
            "delta_roll": delta_roll,
            "delta_pitch": delta_pitch,
            "delta_yaw": delta_yaw,
            "gripper": self.gripper_state,
            "reset": reset,
        }

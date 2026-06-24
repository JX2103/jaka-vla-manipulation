from lerobot.configs.policies import PreTrainedConfig
from dataclasses import dataclass, field
from typing import List,Dict,Any,Optional
import numpy as np


@PreTrainedConfig.register_subclass("stage_policy")
@dataclass
class StagePolicyConfig(PreTrainedConfig):
    """
    Configuration class for the stage policy.
    """

    type: str = "stage_policy"

    stage_policies: Dict[str, str] = field(default_factory=lambda: {
        # "approach": "pi0remote",
        "approach": "pi0remote_tavla",
        "insert": "pi0remote_tavla"
    })

    stage_policy_configs = {
        "approach": {
            "host_ip": "127.0.0.1",
            "host_port": 8990,
            "n_action_steps": 32,
            # "temporal_ensemble_coeff": None,  # If not None, use temporal ensembling with this coefficient
            "num_history_steps": 10,          # 使用多少个历史时间步
            "history_step_interval": 4,       # 每隔多少帧取一帧
        },
        "insert": {
            "host_ip": "127.0.0.1",
            "host_port": 8990,
            "n_action_steps": 32,
            "num_history_steps": 10,          # 使用多少个历史时间步
            "history_step_interval": 4,       # 每隔多少帧取一帧
        },
    }

    initial_stage: str = "approach"

    T_base_to_arm: Optional[List[List[float]]] = field(default_factory=lambda: np.array([
        [ 9.52837350e-01, -1.26686906e-03,  3.03478795e-01, -1.47474796e-01],
        [ 1.32957418e-03,  9.99999116e-01, -7.74632726e-12,  2.49999780e-02],
        [-3.03478527e-01,  4.03497579e-04,  9.52838192e-01,  1.20913708e+00],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]
    ]))

    # z_threshold: float = 0.82  # 目标深度阈值，单位：米
    z_threshold: float = 0.753  # 目标深度阈值，单位：米
    

    @property
    def observation_delta_indices(self) -> list | None:
        return None

    @property
    def action_delta_indices(self) -> list | None:
        return None

    @property
    def reward_delta_indices(self) -> list | None:
        return None

    def get_optimizer_preset(self):
        # Configuration class doesn't define optimizer presets
        return None

    def get_scheduler_preset(self):
        # Configuration class doesn't define scheduler presets
        return None

    def validate_features(self):
        # No feature validation needed in the configuration class
        pass

from collections import deque
from typing import Any, Dict, Optional

import numpy as np
import torch
from openpi_client import image_tools, websocket_client_policy

from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.stage_policy.configuration_stage_policy import StagePolicyConfig
from lerobot.policies.pi0remote.modeling_pi0remote import PI0RemotePolicy, PI0RemotePolicyTAVLA
from lerobot.policies.pi0remote.configuration_pi0remote import PI0RemoteConfig, PI0RemoteTAVLAConfig
from lerobot.policies.factory import make_policy_config
from lerobot.policies.factory import get_policy_class
from .utils import  get_pose_in_base,pose_xyz_euler_to_xyz_wxyz

def make_policy(
    cfg,
    **kwargs
) -> PreTrainedPolicy:
    policy_cls = get_policy_class(cfg.type)
    kwargs["config"] = cfg
    policy = policy_cls(**kwargs)
    policy.to(cfg.device)
    return policy


class StagePolicy(PreTrainedPolicy):
    """
    Policy that infers actions from a remote OpenPI server via websocket.
    """

    config_class = StagePolicyConfig
    name = "stage_policy"  # Add the policy name
  
    def __init__(self, config: StagePolicyConfig, **kwargs):
        super().__init__(config)
        self.config = config

        self._policies: Dict[str, PreTrainedPolicy] = {}
        for stage_name, policy_name in config.stage_policies.items():
            overrides = config.stage_policy_configs.get(stage_name, {})
            policy_cfg = make_policy_config(policy_type=policy_name, **overrides)
            # override the policy configuration with the provided parameters
            policy_cfg = make_policy_config(policy_type=policy_name, **overrides)

            self._policies[stage_name] = make_policy(policy_cfg)
       
        self._current_stage = config.initial_stage
        self.reset()  # Call reset during initialization

    def reset(self):
        """Reset all sub-policies and set to initial stage."""
        for policy in self._policies.values():
            if hasattr(policy, 'reset'):
                policy.reset()
        self._current_stage = self.config.initial_stage
        if self._current_stage not in self._policies:
            raise ValueError(f"Initial stage '{self._current_stage}' not in defined stages: {list(self._policies.keys())}")

    def get_optim_params(self) -> dict:
        """
        Returns the policy-specific parameters dict to be passed on to the optimizer.
        For a remote policy, this is not applicable, so return an empty dict.
        """
        return {}

    @torch.no_grad()  # Inference should be done without gradients
    def select_action(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        self._current_stage = self._should_switch_stage(batch)
        # current_policy = self._policies[self._current_stage]
        current_policy = self._policies["approach"]
        
        
        if self._current_stage == "approach":
            stage_id = 0 
        elif self._current_stage == "insert":
            stage_id = 1
        else:
            stage_id = 2
        batch["stage_id"] = stage_id
        return current_policy.select_action(batch)
      

    def predict_action_chunk(self, observations: Dict[str, Any]) -> np.ndarray:
        raise NotImplementedError
        # next_stage = self._should_switch_stage(observations)
        # if next_stage is not None and next_stage in self._policies:
        #     print(f"[StagePolicy] Switching from '{self._current_stage}' to '{next_stage}'")
        #     self._current_stage = next_stage
        #     # 可选：重置新策略的状态（如历史缓冲区）
        #     if hasattr(self._policies[self._current_stage], 'reset'):
        #         self._policies[self._current_stage].reset()

        # current_policy = self._policies[self._current_stage]
        # action = current_policy.predict_action_chunk(observations)
        # return action

    def forward(self, batch):
        raise NotImplementedError


    def _should_switch_stage(self, observation: Dict[str, Any]) -> str | None:
        """
            Switch the stage based on human expertise    
        """
        batch_size = observation["observation.state"].shape[0]
        assert batch_size == 1
        current_stage = self._current_stage

        current_pos = observation["observation.state"][0,:3].to("cpu").numpy()
        current_euler = observation["observation.state"][0,3:6].to("cpu").numpy()

        pose_in_arm = pose_xyz_euler_to_xyz_wxyz(current_pos,current_euler) 
        new_pos, new_quat = get_pose_in_base(pose_in_arm,(self.config.T_base_to_arm))
        z = new_pos[-1]
        if current_stage == "approach":
            # 示例：当 EE 与目标距离 < 0.05m 时，进入 insert 阶段
            if z < self.config.z_threshold:
                return "insert"
        # elif current_stage == "insert":
        #     # 示例：如果插入深度足够（Z 轴到位）或力超过阈值，认为完成
        #     if "observation.force" in observation:
        #         force_z = observation["observation.force"][2]  # 假设 Z 向力
        #         if abs(force_z) > 10.0:  # 单位：N
        #             # 可以选择结束，或触发微调（这里简化为保持）
        #             pass

        # 默认不切换
        return current_stage
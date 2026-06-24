from collections import deque
from typing import Any, Dict, Optional

import numpy as np
import torch
from openpi_client import image_tools, websocket_client_policy

from lerobot.policies.pi0remote.configuration_pi0remote import PI0RemoteConfig,PI0RemoteTAVLAConfig
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.act.modeling_act import ACTTemporalEnsembler


class PI0RemotePolicy(PreTrainedPolicy):
    """
    Policy that infers actions from a remote OpenPI server via websocket.
    """

    config_class = PI0RemoteConfig
    name = "pi0remote"  # Add the policy name

    def __init__(self, config: PI0RemoteConfig, **kwargs):
        super().__init__(config)
        self.config = config

        if config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler = ACTTemporalEnsembler(config.temporal_ensemble_coeff, config.n_action_steps) # We assume that the chunk size equals n_action_steps

        self.reset()  # Call reset during initialization

    def reset(self):
        """This should be called whenever the environment is reset."""
        # For a remote policy, reset might involve sending a reset command to the server
        # or just resetting internal state if any.
        self._client = websocket_client_policy.WebsocketClientPolicy(host=self.config.host_ip, port=self.config.host_port)

        self._action_queue = deque([], maxlen=self.config.n_action_steps)
        self._last_smoothed_action = None
        self._last_smoothed_delta = None
        self._warned_missing_qp_solver = False
        
        # 直接存储最新一次预测的 effort 和 is_contact（整个chunk），不使用队列
        self.current_predicted_effort = None
        self.current_predicted_is_contact = None

        print("PI0RemotePolicy reset called.")

        if self.config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler.reset()

    def get_optim_params(self) -> dict:
        return {}

    @torch.no_grad()
    def select_action(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.config.temporal_ensemble_coeff is not None:
            preds = self.predict_action_chunk(batch)
            actions = preds["actions"][:, : self.config.n_action_steps]
            action = self.temporal_ensembler.update(actions)
            
            if "predicted_effort" in preds:
                self.current_predicted_effort = preds["predicted_effort"]
            if "predicted_is_contact" in preds:
                self.current_predicted_is_contact = preds["predicted_is_contact"]
                
            return action[0] 
         
        if len(self._action_queue) == 0:
            assert batch["observation.state"].shape[0] == 1, "Batch size should be 1 for remote inference."
            preds = self.predict_action_chunk(batch)

            if "predicted_effort" in preds:
                self.current_predicted_effort = preds["predicted_effort"]
            if "predicted_is_contact" in preds:
                self.current_predicted_is_contact = preds["predicted_is_contact"]
            actions = preds["actions"][:, : self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))
        next_action = self._action_queue.popleft()
        return next_action[0]

    def process_obs(self,batch):
        observation = {}
        for name, tensor in batch.items():
            if name.startswith("observation"):
                if isinstance(tensor, torch.Tensor):
                    restored_tensor = tensor.cpu()

                if "image" in name:
                    restored_tensor = restored_tensor.permute(0,2,3,1)  # C, H, W -> H, W, C
                    restored_tensor = (restored_tensor * 255).to(torch.uint8) 
                    restored_tensor = image_tools.convert_to_uint8(
                        image_tools.resize_with_pad(restored_tensor.numpy(), width=224, height=224)
                    )
                    restored_tensor = torch.from_numpy(restored_tensor)

                observation[name] = restored_tensor.numpy()

        observation["prompt"] = batch["task"]
        return observation
         
    def forward(self, batch):
        stage_id = None
        if "stage_id" in batch.keys():
            stage_id = batch["stage_id"]
        batch = self.process_obs(batch) 
        batch_size = batch["observation.state"].shape[0]
        
        remote_actions = []
        remote_efforts = []
        remote_contacts = []
        remote_freq = []
        
        for i in range(batch_size):
            obs = {key: batch[key][i] for key in batch}
            obs["prompt"] = batch["prompt"] 
            if stage_id is not None:
                obs["observation.stage_id"] = stage_id
                
            res = self._client.infer(obs)
            # 保存不同的输出
            remote_actions.append(res["actions"])
            if "predicted_effort" in res:
                remote_efforts.append(res["predicted_effort"])
            if "predicted_is_contact" in res:
                remote_contacts.append(res["predicted_is_contact"])
            if "predicted_freq" in res:
                remote_freq.append(res["predicted_freq"])

        # 构建返回字典
        out_dict = {"actions": np.stack(remote_actions)}
        if remote_efforts:
            out_dict["predicted_effort"] = np.stack(remote_efforts)
        if remote_contacts:
            out_dict["predicted_is_contact"] = np.stack(remote_contacts)
        if remote_freq:
            out_dict["predicted_freq"] = np.stack(remote_freq)
            
        return out_dict

    def _smooth_action_chunk(self, actions: np.ndarray, current_state: Any | None = None) -> np.ndarray:
        if not self.config.action_smoothing_enabled or self.config.action_smoothing_dims <= 0:
            return actions
        if actions.ndim != 3:
            return actions

        return actions

        try:
            import cvxpy as cp
        except ImportError:
            if not self._warned_missing_qp_solver:
                print("cvxpy is not installed; skip QP action smoothing.")
                self._warned_missing_qp_solver = True
            return actions

        smoothed = actions.copy()
        batch_size, horizon, action_dim = smoothed.shape
        smooth_dims = min(self.config.action_smoothing_dims, action_dim)
        if horizon < 2:
            return smoothed

        current_xyz = None
        if current_state is not None:
            if isinstance(current_state, torch.Tensor):
                current_xyz = current_state.detach().cpu().numpy()
            else:
                current_xyz = np.asarray(current_state)
            current_xyz = current_xyz[:, :smooth_dims]

        dt = self.config.action_smoothing_dt
        max_step = self.config.action_smoothing_vmax * dt
        max_second_diff = self.config.action_smoothing_amax * dt * dt

        last_actions = []
        last_deltas = []
        for batch_idx in range(batch_size):
            ref = smoothed[batch_idx, :, :smooth_dims].astype(np.float64)
            start = current_xyz[batch_idx] if current_xyz is not None else ref[0]
            p = cp.Variable((horizon, smooth_dims))

            cost = self.config.action_smoothing_w_track * cp.sum_squares(p - ref)
            cost += self.config.action_smoothing_w_goal * cp.sum_squares(p[-1] - ref[-1])
            cost += self.config.action_smoothing_w_vel * cp.sum_squares(p[1:] - p[:-1])
            if horizon >= 3:
                acc = p[2:] - 2.0 * p[1:-1] + p[:-2]
                cost += self.config.action_smoothing_w_acc * cp.sum_squares(acc)
            if horizon >= 4:
                jerk = p[3:] - 3.0 * p[2:-1] + 3.0 * p[1:-2] - p[:-3]
                cost += self.config.action_smoothing_w_jerk * cp.sum_squares(jerk)
            if self._last_smoothed_delta is not None and self._last_smoothed_delta.shape[0] > batch_idx:
                cost += self.config.action_smoothing_w_start_vel * cp.sum_squares(
                    (p[1] - p[0]) - self._last_smoothed_delta[batch_idx]
                )

            constraints = [
                p[0] == start,
                p[1:] - p[:-1] <= max_step,
                p[1:] - p[:-1] >= -max_step,
            ]
            if horizon >= 3:
                constraints += [
                    acc <= max_second_diff,
                    acc >= -max_second_diff,
                ]

            problem = cp.Problem(cp.Minimize(cost), constraints)
            try:
                problem.solve(solver=cp.OSQP, warm_start=True, verbose=False)
            except cp.error.SolverError:
                problem.solve(warm_start=True, verbose=False)

            if p.value is None:
                continue

            smoothed[batch_idx, :, :smooth_dims] = p.value.astype(smoothed.dtype)
            last_actions.append(smoothed[batch_idx, -1, :smooth_dims].copy())
            last_deltas.append((smoothed[batch_idx, -1, :smooth_dims] - smoothed[batch_idx, -2, :smooth_dims]).copy())

        if last_actions:
            self._last_smoothed_action = np.stack(last_actions)
            self._last_smoothed_delta = np.stack(last_deltas)
        return smoothed

    def predict_action_chunk(self, observations: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        try:
            out_dict = self.forward(observations)
            if out_dict is None or "actions" not in out_dict:
                raise ValueError("Remote inference did not return 'actions' key.")
            out_dict["actions"] = self._smooth_action_chunk(
                out_dict["actions"], observations.get("observation.state")
            )

            res_dict = {}
            for k, v in out_dict.items():
                if not v.flags["WRITEABLE"]:
                    v = v.copy()
                res_dict[k] = torch.from_numpy(v).to(self.config.device)
                
            return res_dict

        except Exception as e:
            print(f"Error during remote inference: {e}")
            return None

class PI0RemotePolicyTAVLA(PI0RemotePolicy):
    config_class = PI0RemoteTAVLAConfig
    name = "pi0remote_tavla"  # Add the policy name
    effort_history_list = deque(maxlen=10000)

    def reset(self):
        self.effort_history_list = deque(maxlen=10000)
        super().reset()


    def select_action(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        effort = batch["observation.state"][:, 7:13]  # (batch, 6)
        self.effort_history_list.append(effort)  # 存当前帧

        # 构建历史effort序列
        history_efforts = []

        for idx in self.config.history_idx:
            if len(self.effort_history_list) + idx >= 0:
                e = self.effort_history_list[idx]
            else:
                e = self.effort_history_list[0] # 不足时用最后一个填充
            history_efforts.append(e)

        # 拼接成张量: (10, batch, 6)
        batch["observation.effort"] = torch.stack(history_efforts, dim=0).permute(1, 0, 2)

        # 调用父类的select_action
        return super().select_action(batch)
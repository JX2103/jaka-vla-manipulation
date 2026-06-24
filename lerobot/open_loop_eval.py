import logging
import torch
from dataclasses import dataclass, field
import matplotlib.pyplot as plt
from dataclasses import dataclass, asdict
from pprint import pformat
from pathlib import Path
import torch.nn.functional as F
import json
from lerobot.configs import parser
from lerobot.datasets.lerobot_dataset import LeRobotDataset,LeRobotDatasetMetadata
from lerobot.policies.factory import make_policy
from lerobot.utils.utils import init_logging, get_safe_torch_device
from lerobot.policies.factory import get_policy_class,make_policy_config
from tqdm import tqdm
from collections import defaultdict
import csv
import math
from torch.utils.data import Subset  # 新增引用
import plotly.graph_objects as go
import numpy as np
from plotly.subplots import make_subplots

def debug():
    import debugpy
    debugpy.listen(("0.0.0.0", 5678))
    print("✅ Waiting for debugger to attach on port 5678...")
    debugpy.wait_for_client()
    print("Start to debugging")


def resize_img_tensor(img_tensor: torch.Tensor, size=(360, 640)):
    """
    img_tensor: (C,H,W) 或 (B,C,H,W)
    返回 resize 后的 tensor
    """
    if img_tensor.dim() == 3:
        img_tensor = img_tensor.unsqueeze(0)
        out = F.interpolate(img_tensor, size=size, mode="bilinear", align_corners=False)
        return out.squeeze(0)
    elif img_tensor.dim() == 4:
        return F.interpolate(img_tensor, size=size, mode="bilinear", align_corners=False)
    else:
        raise ValueError(f"Unsupported image shape {img_tensor.shape}")
    


# ====== 配置结构 ======
@dataclass
class EvalConfig:
    dataset_repo_id: str
    policy: str | None = None
    ckpt_path: str | None = None
    save_analysis_dir: str | None=None
    episode_index: list[int] | None = None
    analyze_worst_k: int = 4
    metric: str = "RMSE"
    n_action_step: int = 32
    image_keys: list[str] = field(default_factory=lambda: ["observation.images.head_camera", "observation.images.wrist_left_camera"])
    mode: str = "joint"  # joint or pose
    use_force_sensor: bool = False
    use_joint_torque: bool = False
    save_path: str = "eval_result.png"
    batch_size: int = 8
    interval: int = 1
    use_effort_history: bool = False # This is used for ta-vla model
    effort_num_frames: int = 10  # Number of effort frames to sample
    effort_interval: int = 4  # Interval between frames (in frame units)
    normalize_before_loss: bool = True
    task_name: str | None = None  # Name of the task or model for organizing results

def export_dynamic_trajectory_3d(pred_chunk, gt_chunk, frame_idx, loss_val, save_path, 
                                 swap_yz=False, invert_z=False, invert_y=False,
                                 visual_span=0.1, 
                                 grid_interval=0.01):
    T = pred_chunk.shape[0]
    
    # === 0. 数据准备 & 坐标修正 ===
    pred_xyz = pred_chunk[:, :3].copy()
    gt_xyz = gt_chunk[:, :3].copy()
    
    if swap_yz:
        pred_xyz[:, [1, 2]] = pred_xyz[:, [2, 1]]
        gt_xyz[:, [1, 2]] = gt_xyz[:, [2, 1]]
    if invert_z:
        pred_xyz[:, 2] = -pred_xyz[:, 2]
        gt_xyz[:, 2] = -gt_xyz[:, 2]
    if invert_y:
        pred_xyz[:, 1] = -pred_xyz[:, 1]
        gt_xyz[:, 1] = -gt_xyz[:, 1]

    pred_gripper = pred_chunk[:, -1]
    gt_gripper = gt_chunk[:, -1]

    # === 1. 3D 坐标范围计算 ===
    all_x = np.concatenate([pred_xyz[:,0], gt_xyz[:,0]])
    all_y = np.concatenate([pred_xyz[:,1], gt_xyz[:,1]])
    all_z = np.concatenate([pred_xyz[:,2], gt_xyz[:,2]])
    
    def get_fixed_span_range(min_v, max_v, span_threshold):
        center = (min_v + max_v) / 2
        actual_span = max_v - min_v
        final_span = max(actual_span * 1.2, span_threshold)
        return [center - final_span / 2, center + final_span / 2]

    range_x = get_fixed_span_range(np.min(all_x), np.max(all_x), visual_span)
    range_y = get_fixed_span_range(np.min(all_y), np.max(all_y), visual_span)
    range_z = get_fixed_span_range(np.min(all_z), np.max(all_z), visual_span)

    # === 2. 创建子图画布 (1行2列) ===
    # type='scene' 代表 3D 图， type='xy' 代表 2D 平面图
    fig = make_subplots(
        rows=1, cols=2,
        column_widths=[0.6, 0.4], # 左边 3D 占 60%，右边 2D 占 40%
        specs=[[{"type": "scene"}, {"type": "xy"}]],
        subplot_titles=("3D Spatial Trajectory", "Gripper Width (1D)")
    )

    # =========================================
    # 3. 添加静态背景 (Background Traces)
    # =========================================
    
    # --- [Trace 0-1] 3D 背景轨迹 ---
    fig.add_trace(go.Scatter3d(x=gt_xyz[:,0], y=gt_xyz[:,1], z=gt_xyz[:,2], mode='lines', name='GT Plan (3D)', line=dict(color='green', width=2), opacity=0.15, hoverinfo='skip'), row=1, col=1)
    fig.add_trace(go.Scatter3d(x=pred_xyz[:,0], y=pred_xyz[:,1], z=pred_xyz[:,2], mode='lines', name='Pred Plan (3D)', line=dict(color='red', width=2), opacity=0.15, hoverinfo='skip'), row=1, col=1)

    # --- [Trace 2-3] 2D 夹爪完整曲线 ---
    time_steps = list(range(T))
    fig.add_trace(go.Scatter(x=time_steps, y=gt_gripper, mode='lines', name='GT Gripper', line=dict(color='green', width=2), opacity=0.3), row=1, col=2)
    fig.add_trace(go.Scatter(x=time_steps, y=pred_gripper, mode='lines', name='Pred Gripper', line=dict(color='red', width=2, dash='dot'), opacity=0.3), row=1, col=2)

    # =========================================
    # 4. 添加动态初始状态 (Dynamic Traces)
    # =========================================

    # --- [Trace 4-5] 3D 动态轨迹 ---
    fig.add_trace(go.Scatter3d(x=[gt_xyz[0,0]], y=[gt_xyz[0,1]], z=[gt_xyz[0,2]], mode='lines+markers', name='GT Moving', line=dict(color='green', width=5), marker=dict(size=4, color=gt_gripper[0], colorscale='Viridis')), row=1, col=1)
    fig.add_trace(go.Scatter3d(x=[pred_xyz[0,0]], y=[pred_xyz[0,1]], z=[pred_xyz[0,2]], mode='lines+markers', name='Pred Moving', line=dict(color='red', width=5), marker=dict(size=4, color=pred_gripper[0], colorscale='Hot')), row=1, col=1)

    # --- [Trace 6-7] 3D 大头点 ---
    fig.add_trace(go.Scatter3d(x=[gt_xyz[0,0]], y=[gt_xyz[0,1]], z=[gt_xyz[0,2]], mode='markers', marker=dict(size=10, color='green', symbol='diamond'), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter3d(x=[pred_xyz[0,0]], y=[pred_xyz[0,1]], z=[pred_xyz[0,2]], mode='markers', marker=dict(size=10, color='red', symbol='diamond'), showlegend=False), row=1, col=1)

    # --- [Trace 8] 3D 误差连线 ---
    fig.add_trace(go.Scatter3d(x=[gt_xyz[0,0], pred_xyz[0,0]], y=[gt_xyz[0,1], pred_xyz[0,1]], z=[gt_xyz[0,2], pred_xyz[0,2]], mode='lines', line=dict(color='magenta', width=6), showlegend=False), row=1, col=1)

    # --- [Trace 9-10] 2D 动态光标 (Moving Dot) ---
    # 在 2D 图上显示当前时间点的夹爪数值
    fig.add_trace(go.Scatter(x=[0], y=[gt_gripper[0]], mode='markers', marker=dict(size=12, color='green'), showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=[0], y=[pred_gripper[0]], mode='markers', marker=dict(size=12, color='red', symbol='x'), showlegend=False), row=1, col=2)

    # =========================================
    # 5. 布局设置
    # =========================================
    fig.update_layout(
        title=f"Analysis @ Frame {frame_idx} (RMSE: {loss_val:.4f})",
        # 3D 场景设置
        scene=dict(
            xaxis=dict(range=range_x, title='X (m)', dtick=grid_interval),
            yaxis=dict(range=range_y, title='Y (m)', dtick=grid_interval),
            zaxis=dict(range=range_z, title='Z (m)', dtick=grid_interval),
            aspectmode='data',
            camera=dict(up=dict(x=0, y=0, z=1))
        ),
        # 2D 坐标轴设置
        xaxis2=dict(title='Time Step', range=[-1, T]),
        yaxis2=dict(title='Width', range=[min(np.min(gt_gripper), np.min(pred_gripper))-0.1, max(np.max(gt_gripper), np.max(pred_gripper))+0.1]),
        
        # 播放按钮
        updatemenus=[dict(
            type="buttons", showactive=False, y=0, x=1.1,
            buttons=[
                dict(label="Play", method="animate", args=[None, dict(frame=dict(duration=150, redraw=True), fromcurrent=True, mode="immediate")]), # 稍微加快一点点 150ms
                dict(label="Pause", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))])
            ]
        )]
    )

    # =========================================
    # 6. 生成帧 (Frames)
    # =========================================
    frames = []
    for t in range(T):
        # 准备数据切片
        gt_slice_x, gt_slice_y, gt_slice_z = gt_xyz[:t+1, 0], gt_xyz[:t+1, 1], gt_xyz[:t+1, 2]
        pred_slice_x, pred_slice_y, pred_slice_z = pred_xyz[:t+1, 0], pred_xyz[:t+1, 1], pred_xyz[:t+1, 2]

        frames.append(go.Frame(
            data=[
                # --- 静态背景 (不变) ---
                go.Scatter3d(x=gt_xyz[:,0]), # 0
                go.Scatter3d(x=pred_xyz[:,0]), # 1
                go.Scatter(x=time_steps), # 2
                go.Scatter(x=time_steps), # 3
                
                # --- 3D 动态更新 ---
                go.Scatter3d(x=gt_slice_x, y=gt_slice_y, z=gt_slice_z, marker=dict(color=gt_gripper[:t+1])), # 4: GT Trail
                go.Scatter3d(x=pred_slice_x, y=pred_slice_y, z=pred_slice_z, marker=dict(color=pred_gripper[:t+1])), # 5: Pred Trail
                go.Scatter3d(x=[gt_xyz[t,0]], y=[gt_xyz[t,1]], z=[gt_xyz[t,2]]), # 6: GT Head
                go.Scatter3d(x=[pred_xyz[t,0]], y=[pred_xyz[t,1]], z=[pred_xyz[t,2]]), # 7: Pred Head
                go.Scatter3d(x=[gt_xyz[t,0], pred_xyz[t,0]], y=[gt_xyz[t,1], pred_xyz[t,1]], z=[gt_xyz[t,2], pred_xyz[t,2]]), # 8: Link
                
                # --- 2D 动态更新 ---
                go.Scatter(x=[t], y=[gt_gripper[t]]), # 9: GT Dot
                go.Scatter(x=[t], y=[pred_gripper[t]]) # 10: Pred Dot
            ],
            name=str(t),
            traces=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10] # 必须包含所有变化的 trace index
        ))
    
    fig.frames = frames

    # Slider
    fig.update_layout(sliders=[dict(active=0, yanchor="top", xanchor="left", currentvalue=dict(font=dict(size=20), prefix="Step: ", visible=True, xanchor="right"), transition=dict(duration=0), pad=dict(b=10, t=50), len=0.9, x=0.1, y=0, steps=[dict(args=[[str(t)], dict(frame=dict(duration=0, redraw=True), mode="immediate", transition=dict(duration=0))], label=str(t), method="animate") for t in range(T)])])

    fig.write_html(save_path, auto_play=False)
    

# ====== 主评估循环 ======
def eval_loop_single(cfg, policy=None):
    """
    Evaluate policy on a single episode.
    Updates:
    1. Separates Pose Loss (Action[:-1]) and Gripper Loss (Action[-1]).
    2. Plots Pose RMSE and Gripper RMSE on the same chart.
    3. Keeps interactive 3D plots functionality.
    """
    # 设置输出目录
    target_ep_idx = cfg.episode_index[0] if cfg.episode_index else 0
    if cfg.save_analysis_dir:
        analysis_dir = Path(cfg.save_analysis_dir)
    else:
        repo_part = cfg.dataset_repo_id.replace("/", "_")
        ep_part = f"ep{target_ep_idx}"
        sub_dir = f"{repo_part}_{ep_part}_eval_analysis"
        if cfg.task_name:
            analysis_dir = Path(cfg.task_name) / sub_dir
        else:
            analysis_dir = Path(sub_dir)
    analysis_dir.mkdir(parents=True, exist_ok=True)
    logging.info(f"Saving data to: {analysis_dir}")

    # 保存配置
    config_path = analysis_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(asdict(cfg), f, indent=4)
    logging.info(f"Config saved to {config_path}")

    # 强制将 batch_size 设为 1
    cfg.batch_size = 1
    logging.info(f"Start evaluation (Time Series Mode), N={cfg.n_action_step}, Batch Size={cfg.batch_size}")

    # 1. 数据集初始化
    dataset_meta = LeRobotDatasetMetadata(cfg.dataset_repo_id)
    delta_timestamps = {}
    if cfg.use_effort_history:
        effort_start_offset = - (cfg.effort_num_frames - 1) * cfg.effort_interval
        effort_history = tuple((cfg.effort_interval * i + effort_start_offset for i in range(cfg.effort_num_frames)))
        delta_timestamps["observation.effort"] = [t / dataset_meta.fps for t in effort_history]
    delta_timestamps["action"] = [t / dataset_meta.fps for t in range(cfg.n_action_step)]
    delta_timestamps["observation.is_contact"] =  [t / dataset_meta.fps for t in range(cfg.n_action_step)]

    dataset = LeRobotDataset(
        cfg.dataset_repo_id,
        delta_timestamps=delta_timestamps,
    )

    # 获取归一化参数
    action_stats = dataset_meta.stats["action"]

    # 筛选指定 Episode
    logging.info(f"Evaluating Episode: {target_ep_idx}")

    start_frame = dataset.episode_data_index["from"][target_ep_idx].item()
    end_frame = dataset.episode_data_index["to"][target_ep_idx].item()
    
    selected_indices = list(range(start_frame, end_frame, cfg.interval))
    logging.info(f"Total frames to evaluate: {len(selected_indices)}")

    dataset = Subset(dataset, selected_indices)

    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1, 
        num_workers=4,
        shuffle=False, 
        pin_memory=True
    )

    frame_details = []  # 存完整数据给3D图用
    
    time_steps = []
    # === 修改：分开存储 Loss ===
    loss_suffix = "_Normalized_RMSE" if cfg.normalize_before_loss else "_RMSE"
    loss_history = {
        f"Pose{loss_suffix}": [],
        f"Gripper{loss_suffix}": []
    }

    with torch.no_grad():
        for i, batch in enumerate(tqdm(data_loader, desc="Evaluating timeline", unit="step")):
            print("Force:",batch["observation.effort"][-1][-1])
            
            # --- 数据搬运 ---
            obs = {}
            for key in cfg.image_keys:
                if key in batch: obs[key] = batch[key].to("cuda", non_blocking=True)
            for key, value in batch.items():
                if key not in obs:
                    if isinstance(value, torch.Tensor):
                        obs[key] = value.to("cuda", non_blocking=True)
                    else:
                        obs[key] = value
            
            if isinstance(obs["task"], list):
                obs["task"] = obs["task"][0]
            elif obs["task"].dim() > 0:
                obs["task"] = obs["task"][0]

            # obs["task"] = "Insert the USB flash into the usb strip  Current Subtask: "
            # --- 推理 ---
            is_contact = obs["observation.is_contact"]
            if is_contact.sum() > 0:
                 1 + 1
            pred_actions = policy.predict_action_chunk(obs)
            if pred_actions.dim() == 2: pred_actions = pred_actions.unsqueeze(0)

            gt_actions = batch["action"].to("cuda")
            if gt_actions.dim() == 2: gt_actions = gt_actions.unsqueeze(0)

            action_is_pad = obs['action_is_pad'].to("cuda")
            if action_is_pad.dim() == 3: action_is_pad = action_is_pad.squeeze(0)

            # --- 取出数据 ---
            pred_t = pred_actions[0]     # [T, A]
            gt_t = gt_actions[0]         # [T, A]
            pad_t = action_is_pad[0]     # [T]

            valid_mask = ~pad_t          # [T]
            valid_indices = valid_mask.nonzero(as_tuple=True)[0]

            if valid_indices.numel() > 0:
                pred_valid = pred_t[valid_indices] # [Valid_T, A]
                gt_valid = gt_t[valid_indices]     # [Valid_T, A]

                # 准备用于计算loss的数据
                if cfg.normalize_before_loss:
                    mean = torch.tensor(action_stats["mean"]).to("cuda")
                    std = torch.tensor(action_stats["std"]).to("cuda")
                    pred_for_loss = ((pred_valid - mean ) / std)
                    gt_for_loss = ((gt_valid - mean) / std)
                else:
                    pred_for_loss = pred_valid
                    gt_for_loss = gt_valid

                # === 修改：分开计算位姿和夹爪的 Loss ===
                # 假设：最后一维是夹爪，前面是位姿
                # Pose: [Valid_T, A-1]
                # Gripper: [Valid_T, 1]

                # 1. Pose RMSE (在指定空间)
                pose_pred = pred_for_loss[:, :-1]
                pose_gt = gt_for_loss[:, :-1]
                pose_mse = torch.mean((pose_pred - pose_gt) ** 2).item()
                pose_rmse = math.sqrt(pose_mse)

                # 2. Gripper RMSE (在指定空间)
                grip_pred = pred_for_loss[:, -1]
                grip_gt = gt_for_loss[:, -1]
                grip_mse = torch.mean((grip_pred - grip_gt) ** 2).item()
                grip_rmse = math.sqrt(grip_mse)

                # 计算总 RMSE 用于排序找 worst case (在指定空间)
                total_mse = torch.mean((pred_for_loss - gt_for_loss) ** 2).item()
                total_rmse = math.sqrt(total_mse)

                # 存入详情 (给3D图用，这里存完整向量)
                frame_details.append({
                    "frame_idx": i * cfg.interval,
                    "loss": total_rmse, # 排序依据
                    "pred": pred_valid.cpu().numpy(),
                    "gt": gt_valid.cpu().numpy()
                })
            else:
                pose_rmse = grip_rmse = 0.0

            # 记录曲线数据
            time_steps.append(i * cfg.interval)
            loss_history[f"Pose{loss_suffix}"].append(pose_rmse)
            loss_history[f"Gripper{loss_suffix}"].append(grip_rmse)
            

    # === 修改：绘图逻辑 (只画 Pose 和 Gripper 的 RMSE) ===
    logging.info("Plotting Separated RMSE Curves...")

    plt.figure(figsize=(12, 6))

    pose_key = f"Pose{loss_suffix}"
    gripper_key = f"Gripper{loss_suffix}"
    normalized_str = "Normalized " if cfg.normalize_before_loss else ""

    # 绘制 Pose RMSE (蓝色)
    plt.plot(time_steps, loss_history[pose_key], label=f"Pose {normalized_str}RMSE", color='b', linewidth=1.5)

    # 绘制 Gripper RMSE (橙色)
    plt.plot(time_steps, loss_history[gripper_key], label=f"Gripper {normalized_str}RMSE", color='orange', linewidth=1.5, linestyle='--')

    plt.title(f"{normalized_str}Prediction Error: Pose vs. Gripper (Episode {target_ep_idx})", fontsize=16)
    plt.xlabel("Time Step (Frame Index)", fontsize=14)
    plt.ylabel(f"{normalized_str}RMSE (Avg over {cfg.n_action_step} steps)", fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    save_filename = str(analysis_dir / f"eval_episode_{target_ep_idx}_loss_curve.png")
    plt.tight_layout()
    plt.savefig(save_filename, dpi=300)
    plt.close()
    
    # === 保存 CSV (更新表头) ===
    csv_path = str(analysis_dir / f"eval_episode_{target_ep_idx}_data.csv")
    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Frame", pose_key, gripper_key]) # 更新表头
        for idx, t in enumerate(time_steps):
            writer.writerow([t, loss_history[pose_key][idx], loss_history[gripper_key][idx]])
            
    logging.info(f"Raw data saved to {csv_path}")

    # 计算并打印平均 RMSE
    avg_pose_rmse = sum(loss_history[pose_key]) / len(loss_history[pose_key]) if loss_history[pose_key] else 0.0
    avg_gripper_rmse = sum(loss_history[gripper_key]) / len(loss_history[gripper_key]) if loss_history[gripper_key] else 0.0
    logging.info(f"Avg Pose {normalized_str}RMSE: %.4f", avg_pose_rmse)
    logging.info(f"Avg Gripper {normalized_str}RMSE: %.4f", avg_gripper_rmse)

    # 保存总结到文件
    summary_path = analysis_dir / "evaluation_summary.txt"
    with open(summary_path, "w") as f:
        f.write(f"Evaluation Summary\n")
        f.write(f"=================\n")
        f.write(f"Dataset: {cfg.dataset_repo_id}\n")
        f.write(f"Episode: {target_ep_idx}\n")
        f.write(f"Task Name: {cfg.task_name or 'N/A'}\n")
        f.write(f"Normalized Before Loss: {cfg.normalize_before_loss}\n")
        f.write(f"Avg Pose {normalized_str}RMSE: {avg_pose_rmse:.4f}\n")
        f.write(f"Avg Gripper {normalized_str}RMSE: {avg_gripper_rmse:.4f}\n")
    logging.info(f"Summary saved to {summary_path}")

    # === 生成 3D 交互图 ===
    logging.info(f"Generating interactive HTML plots to: {analysis_dir}")

    sorted_frames = sorted(frame_details, key=lambda x: x["loss"], reverse=True)
    top_k_frames = sorted_frames[:cfg.analyze_worst_k]

    if not top_k_frames:
        logging.warning("No valid frames found to plot.")
    else:
        for rank, item in enumerate(top_k_frames):
            # 文件名里带上 Pose 和 Grip 的区分没必要，还是用总 Loss 或者 Frame ID 标识
            fname = f"rank{rank+1}_frame_{item['frame_idx']}_rmse_{item['loss']:.4f}.html"
            save_path = str(analysis_dir / fname)

            logging.info(f"Exporting Rank {rank+1} -> {save_path}")

            export_dynamic_trajectory_3d(
                pred_chunk=item["pred"],
                gt_chunk=item["gt"],
                frame_idx=item["frame_idx"],
                loss_val=item["loss"],
                save_path=save_path,
                # 可以在这里设置您的参数
                # swap_yz=True,
                # visual_span=0.1
            )

    logging.info("Interactive analysis done.")
    return frame_details

def eval_loop(cfg, policy=None):
    """
    Evaluate policy on LeRobotDataset and compute multiple metrics.
    """
    logging.info(f"Start evaluation, N={cfg.n_action_step}")

    # 设置输出目录
    if cfg.save_analysis_dir:
        output_dir = Path(cfg.save_analysis_dir)
    else:
        repo_part = cfg.dataset_repo_id.replace("/", "_")
        episodes_str = "_".join(map(str, cfg.episode_index)) if cfg.episode_index and len(cfg.episode_index) <= 3 else ("multi_eps" if cfg.episode_index else "all_eps")
        sub_dir = f"{repo_part}_{episodes_str}_eval_results"
        if cfg.task_name:
            output_dir = Path(cfg.task_name) / sub_dir
        else:
            output_dir = Path(sub_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.info(f"Saving results to: {output_dir}")

    # 保存配置
    config_path = output_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(asdict(cfg), f, indent=4)
    logging.info(f"Config saved to {config_path}")

    # 加载数据集
    dataset_meta = LeRobotDatasetMetadata(cfg.dataset_repo_id)

    # 获取归一化参数（如果需要）
    action_stats = dataset_meta.stats["action"]

    delta_timestamps = {}

    if cfg.use_effort_history:
        effort_start_offset = - (cfg.effort_num_frames - 1) * cfg.effort_interval
        effort_history = tuple((cfg.effort_interval * i + effort_start_offset for i in range(cfg.effort_num_frames)))
        delta_timestamps["observation.effort"] = [t / dataset_meta.fps for t in effort_history]

    delta_timestamps["action"] = [t / dataset_meta.fps for t in range(cfg.n_action_step)]

    dataset = LeRobotDataset(
        cfg.dataset_repo_id,
        delta_timestamps=delta_timestamps,
    )

     # 2. === 核心优化：直接筛选需要的帧索引 ===
    # 如果 cfg.episode_index 为 None，则使用所有 episode
    target_episodes = cfg.episode_index if cfg.episode_index is not None else range(dataset.num_episodes)
    
    episode_index = cfg.episode_index or list(range(dataset.num_episodes))
    
    logging.info(f"Filtering dataset for episodes: {target_episodes}")
    selected_indices = []
    for ep_idx in target_episodes:
        # LeRobotDataset 的 episode_data_index 存储了每个 episode 的起始和结束帧索引
        # 结构通常是: {'from': tensor([...]), 'to': tensor([...])}
        start_frame = dataset.episode_data_index["from"][ep_idx].item()
        end_frame = dataset.episode_data_index["to"][ep_idx].item()
        
        # 将该 episode 内的帧索引加入列表
        # 这里直接应用 cfg.interval (步长)，进一步减少数据读取量
        selected_indices.extend(range(start_frame, end_frame, cfg.interval))

    dataset = Subset(dataset, selected_indices)
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        num_workers=4,
        shuffle=False, # 评估通常不打乱，保持时序（虽然对单帧评估影响不大，但有助于调试）
        pin_memory=True
    )

    # 推理 + 计算指标
    with torch.no_grad():
        # 使用 defaultdict 存储每个预测步的指标
        metrics_per_step = {
            "MSE": defaultdict(list),
            "RMSE": defaultdict(list),
            "MAE": defaultdict(list)
        }


        for i, batch in enumerate(tqdm(data_loader, desc="Evaluating policy", unit="batch")):
            if i % cfg.interval != 0 or batch["episode_index"][0].item() not in episode_index:
                continue
            obs = {}
            for key in cfg.image_keys:
                if key in batch:
                    obs[key] = batch[key].to("cuda")

            for key, value in batch.items():
                if key not in obs:
                    if isinstance(value, torch.Tensor):
                        obs[key] = value.to("cuda")
                    else:
                        obs[key] = value

            obs["task"] = obs["task"][0]
            # pred_actions: [batch_size, n_action_step, action_dim] 或 [1, n_action_step, ...]
            pred_actions = policy.predict_action_chunk(obs).squeeze(0)  # 变成 [n_action_step, ...]
            if pred_actions.dim() == 2:
                # 如果 squeeze 后是 [T, A]，则添加 batch 维度
                pred_actions = pred_actions.unsqueeze(0)  # [1, T, A]
            # 现在 pred_actions 是 [B, T, A]

            gt_actions = batch["action"].squeeze(0).to("cuda")  # 同样处理
            if gt_actions.dim() == 2:
                gt_actions = gt_actions.unsqueeze(0)
            # gt_actions: [B, T, A]

            # 获取 action_is_pad
            action_is_pad = obs['action_is_pad'].to("cuda")  # [B, T]
            action_is_pad = action_is_pad.squeeze(0) if action_is_pad.dim() == 3 else action_is_pad  # [B, T]

            T = cfg.n_action_step  # cfg.n_action_step

            # 对每个预测时间步 t 计算误差
            for t in range(T):
                pred_t = pred_actions[:, t, :]  # [B, A]
                gt_t = gt_actions[:, t, :]      # [B, A]
                pad_t = action_is_pad[:, t]     # [B], True 表示该样本在第 t 步是 pad

                valid_mask = ~pad_t             # [B], True 表示有效
                valid_indices = valid_mask.nonzero(as_tuple=True)[0]

                if valid_indices.numel() == 0:
                    # 该时间步没有有效样本，跳过或记为 NaN
                    mse_t = rmse_t = mae_t = float('nan')
                else:
                    pred_valid = pred_t[valid_indices]
                    gt_valid = gt_t[valid_indices]

                    # 根据参数决定是否归一化
                    if cfg.normalize_before_loss:
                        mean = torch.tensor(action_stats["mean"]).to("cuda")
                        std = torch.tensor(action_stats["std"]).to("cuda")
                        pred_for_loss = ((pred_valid - mean) / std)
                        gt_for_loss = ((gt_valid - mean) / std)
                    else:
                        pred_for_loss = pred_valid
                        gt_for_loss = gt_valid

                    mse_t = torch.mean((pred_for_loss - gt_for_loss) ** 2).item()
                    rmse_t = torch.sqrt(torch.mean((pred_for_loss - gt_for_loss) ** 2)).item()
                    mae_t = torch.mean(torch.abs(pred_for_loss - gt_for_loss)).item()

                # 存储第 t 步的指标
                metrics_per_step["MSE"][t].append(mse_t)
                metrics_per_step["RMSE"][t].append(rmse_t)
                metrics_per_step["MAE"][t].append(mae_t)

            # （可选）打印当前 batch 的平均指标（所有步平均）
            # tqdm.write(f"Batch {i + 1} processed.")

    # 绘图：每个指标随预测步数的变化
    # 计算每个时间步的平均指标
    avg_metrics_per_step = {}
    for metric_name, step_dict in metrics_per_step.items():
        avg_metrics_per_step[metric_name] = []
        for t in sorted(step_dict.keys()):
            values = [v for v in step_dict[t] if not math.isnan(v)]  # 过滤 nan
            avg = sum(values) / len(values) if values else float('nan')
            avg_metrics_per_step[metric_name].append(avg)

    # 记录结果
    logging.info("==== Average Metrics per Prediction Step ====")
    for t in range(len(avg_metrics_per_step["MSE"])):
        logging.info(f"Step {t+1}: "
                    f"MSE={avg_metrics_per_step['MSE'][t]:.6f}, "
                    f"RMSE={avg_metrics_per_step['RMSE'][t]:.6f}, "
                    f"MAE={avg_metrics_per_step['MAE'][t]:.6f}")


    # 计算总体指标
    overall_mse = sum(avg_metrics_per_step["MSE"]) / len(avg_metrics_per_step["MSE"])
    overall_rmse = sum(avg_metrics_per_step["RMSE"]) / len(avg_metrics_per_step["RMSE"])
    overall_mae = sum(avg_metrics_per_step["MAE"]) / len(avg_metrics_per_step["MAE"])

    logging.info("==== Overall Average Metrics ====")
    logging.info(
        f"Overall: MSE={overall_mse:.6f}, RMSE={overall_rmse:.6f}, MAE={overall_mae:.6f}"
    )

    # 保存总结到文件
    summary_path = output_dir / "evaluation_summary.txt"
    with open(summary_path, "w") as f:
        f.write(f"Evaluation Summary\n")
        f.write(f"=================\n")
        f.write(f"Dataset: {cfg.dataset_repo_id}\n")
        f.write(f"Episodes: {cfg.episode_index or 'all'}\n")
        f.write(f"Task Name: {cfg.task_name or 'N/A'}\n")
        f.write(f"Normalized Before Loss: {cfg.normalize_before_loss}\n")
        f.write(f"Overall MSE: {overall_mse:.6f}\n")
        f.write(f"Overall RMSE: {overall_rmse:.6f}\n")
        f.write(f"Overall MAE: {overall_mae:.6f}\n")
    logging.info(f"Summary saved to {summary_path}")

    # === 保存到 CSV 文件 ===
    csv_path = str(output_dir / "metrics_per_step.csv")
    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        # 写表头
        writer.writerow(["Step", "MSE", "RMSE", "MAE"])
        # 写每一步的指标
        for t in range(len(avg_metrics_per_step["MSE"])):
            writer.writerow([
                t + 1,
                avg_metrics_per_step["MSE"][t],
                avg_metrics_per_step["RMSE"][t],
                avg_metrics_per_step["MAE"][t]
            ])
        # 写总的平均值
        writer.writerow([])
        writer.writerow(["Overall Average", overall_mse, overall_rmse, overall_mae])

    logging.info(f"Metrics saved to {csv_path}")

    plt.figure(figsize=(12, 8))

    # 预设颜色列表对应三个不同的指标
    colors = ['r', 'g', 'b']
    for idx, (name, values) in enumerate(avg_metrics_per_step.items()):
        # 过滤掉 nan 值并获取有效数据的步数
        valid_values = [v for v in values if not (v != v)]  # 使用 Python 风格检查 nan
        steps = list(range(1, len(values) + 1))  # 步数应该基于原始的 values 列表长度以保持一致性
        
        # 绘制每个指标，使用预设的颜色
        plt.plot(steps, values, marker='o', color=colors[idx], label=name)
        
    # 设置图表标题和坐标轴标签
    plt.xlabel("Prediction Step (Horizon)", fontsize=20)
    plt.ylabel("Metric Value", fontsize=20)
    plt.title("Metrics vs. Prediction Step", fontsize=18)
    plt.grid(True)
    plt.legend(fontsize=16)  # 显示图例

    plt.xticks(fontsize=16)  # 设置X轴刻度字体大小为16
    plt.yticks(fontsize=16)  # 设置Y轴刻度字体大小为16

    plt.tight_layout()
    plt.savefig(str(output_dir / "eval_result.png"), dpi=300)
    plt.close()

    return metrics_per_step, avg_metrics_per_step

# ====== 主入口 ======
@parser.wrap()
def eval(cfg: EvalConfig):
    init_logging()
    logging.info(pformat(asdict(cfg)))

    # Load policy
    policy_cls = get_policy_class(cfg.policy)
    if cfg.ckpt_path:
        policy = policy_cls.from_pretrained(
            cfg.ckpt_path,
        ).to("cuda")
    else:
        model_cfg = make_policy_config(cfg.policy)
        policy = policy_cls(model_cfg)
    policy.eval()
    # eval_loop(policy=policy,cfg=cfg)
    eval_loop_single(policy=policy,cfg=cfg)

if __name__ == "__main__":
    # debug()
    eval()

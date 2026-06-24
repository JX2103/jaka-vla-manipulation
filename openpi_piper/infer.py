import argparse
import json  # 新增：导入 json 模块
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from openpi_client import websocket_client_policy
from tqdm import tqdm


def to_numpy(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-id", default="llly/piper_0623")
    p.add_argument("--episode-index", type=int, default=0)
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    horizon = 32
    meta = LeRobotDatasetMetadata(args.repo_id)
    dataset = LeRobotDataset(
        args.repo_id,
        episodes=[args.episode_index],
        delta_timestamps={"action": [i / meta.fps for i in range(horizon)]},
    )
    client = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    # 加载归一化参数中的 actions std
    with open("checkpoints/piper_0623/29999/assets/llly/piper_0623/norm_stats.json", "r") as f:
        norm_stats = json.load(f)
    action_std = np.array(norm_stats["norm_stats"]["actions"]["std"])

    # ==== 新增：初始化各部分的误差累加器与计数器 ====
    loss_sum = 0.0
    norm_loss_sum = 0.0
    count = 0

    pose_loss_sum = 0.0
    norm_pose_loss_sum = 0.0
    pose_count = 0

    gripper_loss_sum = 0.0
    norm_gripper_loss_sum = 0.0
    gripper_count = 0

    # 维度 6 + 1 + 6 + 1 对应的索引切片
    pose_idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    gripper_idx = [6, 13]
    # ============================================

    last_episode = None
    for i in tqdm(range(len(dataset)), desc=f"episode {args.episode_index}"):
        sample = dataset[i]
        episode = int(to_numpy(sample["episode_index"]))
        if episode != last_episode:
            client.reset()
            last_episode = episode

        obs = {
            "observation.images.front": to_numpy(sample["observation.images.front"]),
            "observation.images.side": to_numpy(sample["observation.images.side"]),
            "observation.images.third": to_numpy(sample["observation.images.third"]),
            "observation.state": to_numpy(sample["observation.state"]),
            "prompt": sample["task"],
        }
        pred = to_numpy(client.infer(obs)["actions"])
        gt = to_numpy(sample["action"])
        
        # 确保 valid_mask 为一维，方便后续对 batch / horizon 维度切片
        valid = ~to_numpy(sample["action_is_pad"]).astype(bool)
        n = min(len(pred), len(gt), len(valid))
        valid_mask = valid[:n].squeeze()  # squeeze 保证是一维 mask

        diff = pred[:n][valid_mask] - gt[:n][valid_mask]
        loss_sum += float(np.square(diff).sum())
        
        # 计算并累加归一化后的 loss
        norm_diff = diff / action_std
        norm_loss_sum += float(np.square(norm_diff).sum())
        count += diff.size

        # ==== 新增：分别提取位姿和夹爪对应的差值并累加 ====
        # 1. 原始误差（Raw Loss）拆分
        diff_pose = diff[:, pose_idx]
        diff_gripper = diff[:, gripper_idx]
        
        pose_loss_sum += float(np.square(diff_pose).sum())
        pose_count += diff_pose.size

        gripper_loss_sum += float(np.square(diff_gripper).sum())
        gripper_count += diff_gripper.size

        # 2. 归一化误差（Normalized Loss）拆分
        norm_diff_pose = norm_diff[:, pose_idx]
        norm_diff_gripper = norm_diff[:, gripper_idx]

        norm_pose_loss_sum += float(np.square(norm_diff_pose).sum())
        norm_gripper_loss_sum += float(np.square(norm_diff_gripper).sum())
        # ================================================

    # ==== 修改：统一打印总误差、位姿误差和夹爪误差 ====
    print("\n" + "="*15 + " Raw Loss " + "="*15)
    print(f"Raw Total Loss: {loss_sum / count:.6f}")
    print(f"Raw Pose Loss: {pose_loss_sum / pose_count if pose_count > 0 else 0:.6f}")
    print(f"Raw Gripper Loss: {gripper_loss_sum / gripper_count if gripper_count > 0 else 0:.6f}")
    
    print("\n" + "="*12 + " Normalized Loss " + "="*12)
    print(f"Normalized Total Loss: {norm_loss_sum / count:.6f}")
    print(f"Normalized Pose Loss: {norm_pose_loss_sum / pose_count if pose_count > 0 else 0:.6f}")
    print(f"Normalized Gripper Loss: {norm_gripper_loss_sum / gripper_count if gripper_count > 0 else 0:.6f}")
    # ================================================


def debug():
    import debugpy
    debugpy.listen(("0.0.0.0", 5678))
    print("✅ Waiting for debugger to attach on port 5678...")
    debugpy.wait_for_client()
    print("Start to debugging")
    
if __name__ == "__main__":
    # debug()
    main()
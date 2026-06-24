# jaka-vla-manipulation

基于 Jaka 机械臂的 VLA 模仿学习项目，支持多模态数据采集、pi0 模型训练与真实机器人在线推理。

## 项目简介

本项目围绕 Jaka 协作机械臂搭建了一套从遥操作数据采集到 VLA 模型训练、再到真实机器人在线推理的完整流程。系统集成了 LeRobot、OpenPI/pi0、RealSense RGB-D 相机、夹爪控制和 6 维力觉数据，用于机械臂抓取、插入等操作任务的模仿学习。

核心流程：

1. 使用键盘或 3D 空间鼠标遥操作 Jaka 机械臂完成任务演示。
2. 通过 LeRobot 记录 RGB 图像、深度图、TCP 位姿、夹爪状态、6 维力/力矩和动作序列。
3. 将采集数据转换为训练所需格式，并计算归一化统计量。
4. 基于 OpenPI/pi0 VLA 模型进行任务数据微调。
5. 通过 websocket 推理服务实时输出动作，并由 LeRobot 客户端下发给机械臂执行。

## 目录结构

```text
.
├── assets/       # 数据采集与推理流程图
├── demo/         # Jaka Python SDK 基础控制示例
├── lerobot/      # LeRobot 适配代码、数据采集和机器人客户端
├── openpi/       # OpenPI/pi0 训练与推理代码
└── openpi_piper/ # 额外实验分支
```

说明：公开仓库中不包含数据集、模型权重、checkpoint、虚拟环境、公司文档和大文件归档。

## 硬件与软件

硬件：

- Jaka 协作机械臂
- RealSense RGB-D 相机
- 夹爪
- 6 维力/力矩传感器
- 可选：3D 空间鼠标

软件：

- Python 3.10+
- LeRobot
- OpenPI / pi0
- Jaka Python SDK
- uv / conda

## 机器人控制

基础控制脚本位于 `demo/`，包括：

- `get_tcp_position.py`：读取末端 TCP 位姿
- `get_joint_pos.py`：读取关节角度
- `get_force_data.py`：读取力传感器数据
- `get_gripper_width.py`：读取夹爪开合状态
- `set_gripper_width.py`：设置夹爪宽度
- `linear_move.py`：末端直线运动
- `join_move.py`：关节空间运动
- `servo_p.py`：高频伺服控制示例

运行前需要安装 Jaka SDK，并通过环境变量指定机器人 IP：

```bash
export JAKA_ROBOT_IP=<your-robot-ip>
python demo/get_tcp_position.py
```

## 数据采集

数据采集基于 LeRobot，入口脚本：

```bash
cd lerobot
conda activate lerobot
JAKA_ROBOT_IP=<your-robot-ip> bash record.sh
```

默认采集配置：

- 采集频率：30 FPS
- 单条 episode 时长：120 秒
- reset 阶段：60 秒
- episode 数量：50
- 数据格式：LeRobot v2
- 默认任务描述：`Pick up the usb and insert it into the socket`

采集流程分为 `recording` 和 `reset` 两个阶段。`recording` 阶段记录机器人完成任务的数据，`reset` 阶段用于恢复物体初始状态并准备下一条数据。

遥操作方式：

- 键盘：W/S 前后，A/D 左右，I/K 上下，J/L 绕 Z 轴旋转
- 3D 空间鼠标：将空间鼠标位移和旋转映射到机械臂末端运动

## 模型训练

训练基于 OpenPI/pi0，并在数据配置中加入 Jaka 机械臂状态、深度图和 6 维力觉信息。

安装依赖：

```bash
cd openpi
pip install uv
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

准备数据后，先计算归一化统计量：

```bash
CUDA_VISIBLE_DEVICES=0 uv run scripts/compute_norm_stats.py --config-name pi0_jaka_tavla_0409
```

启动训练：

```bash
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 \
uv run python scripts/train.py pi0_jaka_tavla_0409 \
  --exp-name=pi0_jaka_tavla_0409 \
  --overwrite
```

训练配置主要位于：

```text
openpi/src/openpi/training/config.py
```

## 在线推理

推理阶段分为服务端和客户端：

1. OpenPI 侧启动策略推理服务，加载训练好的 pi0 checkpoint。
2. LeRobot 侧作为机器人客户端，采集实时观测并请求动作。
3. 客户端将模型输出的动作下发给 Jaka 机械臂执行。

推理服务示例：

```bash
cd openpi
conda activate base
bash test_scripts/test.sh
```

机器人客户端示例：

```bash
cd lerobot
conda activate lerobot
JAKA_ROBOT_IP=<your-robot-ip> bash test.sh
```

## 核心改动点

- 在 LeRobot 中新增 Jaka 机器人适配层，统一封装机械臂连接、TCP 位姿、夹爪、相机和力传感器数据。
- 新增 Jaka 键盘遥操作接口，将按键输入转换为 TCP 增量动作。
- 扩展数据字段，将 RGB-D 图像、机器人状态、夹爪状态和 6 维力觉纳入 LeRobot 数据集。
- 在 OpenPI/pi0 训练配置中接入 Jaka 数据集和多模态观测，用于 VLA 模型微调。
- 搭建 websocket 推理服务与真实机器人执行客户端，实现训练后策略的在线部署。

## 注意事项

- 本仓库不包含模型权重和真实采集数据。
- 真实机器人运行前请确认急停、限位、夹爪和相机连接状态。
- 机器人 IP、相机序列号、力传感器偏置和 reset 位姿需要根据实际设备修改。
- `docs/`、数据集、checkpoint、虚拟环境和大文件归档已从公开版本中排除。

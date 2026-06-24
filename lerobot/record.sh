#!/usr/bin/env bash
set -e
# One-command JAKA teleoperation data recording.
# Optional overrides:
#   DATASET_NAME=jaka_usb_0520 JAKA_ROBOT_IP=<your-robot-ip> ./record.sh
#   EPISODE_TIME_S=180 RESET_TIME_S=30 RESUME=true ./record.sh
#   JAKA_MAX_TRANSLATION_SPEED_MM_S=40 JAKA_MAX_ROTATION_SPEED_RAD_S=0.25 ./record.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if command -v cygpath >/dev/null 2>&1; then
  REPO_ROOT="$(cygpath -w "${SCRIPT_DIR}")"
else
  REPO_ROOT="${SCRIPT_DIR}"
fi

export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH}"

DATASET_USER="${DATASET_USER:-llly}"
DATASET_NAME="${DATASET_NAME:-jaka_teleop_0522}" # 数据集的 ID，每个数据集都有一个独特的名字。这个很重要，后面处理数据会用到
DATASET_ROOT="${DATASET_ROOT:-./dataset/${DATASET_USER}/${DATASET_NAME}}"
DATASET_REPO_ID="${DATASET_REPO_ID:-${DATASET_USER}/${DATASET_NAME}}"
TASK="${TASK:-Pick up the usb and insert it into the socket}"

FPS="${FPS:-30}" # 数据采集的帧率，默认 30
EPISODE_TIME_S="${EPISODE_TIME_S:-120}"
RESET_TIME_S="${RESET_TIME_S:-60}"
NUM_EPISODES="${NUM_EPISODES:-50}" 
RESUME="${RESUME:-false}" # 是否继续采集数据，如果之前采集了部分数据，设置为 true 可以继续采集
VIDEO="${VIDEO:-true}"

JAKA_ID="${JAKA_ID:-jaka}"
JAKA_ROBOT_IP="${JAKA_ROBOT_IP:-<your-robot-ip>}"
JAKA_GRIPPER_OPEN_VALUE="${JAKA_GRIPPER_OPEN_VALUE:-700}" # 夹爪打开时的宽度，这里设置为 700，范围在 0 - 1000 之间
JAKA_GRIPPER_CLOSE_VALUE="${JAKA_GRIPPER_CLOSE_VALUE:-200}" # 夹爪闭合时的宽度，这里设置为 200
JAKA_ENABLE_FORCE_SENSOR="${JAKA_ENABLE_FORCE_SENSOR:-true}" # 是否使用力传感器
JAKA_FORCE_SENSOR_MODE="${JAKA_FORCE_SENSOR_MODE:-1}"
JAKA_FORCE_SENSOR_TYPE="${JAKA_FORCE_SENSOR_TYPE:-3}"
JAKA_MAX_STEP_TRANSLATION_MM="${JAKA_MAX_STEP_TRANSLATION_MM:-5}"

ROBOT_ARGS=(
  --robot.type=jaka
  --robot.id="${JAKA_ID}"
  --robot.robot_ip="${JAKA_ROBOT_IP}"
  --robot.gripper_open_value="${JAKA_GRIPPER_OPEN_VALUE}"
  --robot.gripper_close_value="${JAKA_GRIPPER_CLOSE_VALUE}"
  --robot.enable_force_sensor="${JAKA_ENABLE_FORCE_SENSOR}"
  --robot.force_sensor_mode="${JAKA_FORCE_SENSOR_MODE}"
  --robot.force_sensor_type="${JAKA_FORCE_SENSOR_TYPE}"
  --robot.max_step_translation_mm="${JAKA_MAX_STEP_TRANSLATION_MM}"
  --robot.mode=teleop
)

if [[ -n "${JAKA_SDK_DIR:-}" ]]; then
  ROBOT_ARGS+=(--robot.sdk_dir="${JAKA_SDK_DIR}")
fi

# --teleop.type=space_mouse \ 使用3D 空间鼠标遥操
# --teleop.type=jaka_keyboard \ 使用键盘遥操，WASD控制前后左右移动，JKIL控制旋转和上下移动，

python -m lerobot.record \
  "${ROBOT_ARGS[@]}" \
  --teleop.type=jaka_keyboard \
  --play_sounds=false \
  --dataset.fps="${FPS}" \
  --dataset.root="${DATASET_ROOT}" \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.single_task="${TASK}" \
  --dataset.episode_time_s="${EPISODE_TIME_S}" \
  --dataset.reset_time_s="${RESET_TIME_S}" \
  --dataset.num_episodes="${NUM_EPISODES}" \
  --dataset.video="${VIDEO}" \
  --dataset.push_to_hub=false \
  --resume="${RESUME}" 
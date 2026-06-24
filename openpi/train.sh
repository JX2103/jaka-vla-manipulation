# 计算数据集的统计值
CUDA_VISIBLE_DEVICES=0 uv run scripts/compute_norm_stats.py --config-name pi0_jaka_tavla_0409

# 开始训练模型
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 uv run python scripts/train.py pi0_jaka_tavla_0409 --exp-name=pi0_jaka_tavla_0409 --overwrite 
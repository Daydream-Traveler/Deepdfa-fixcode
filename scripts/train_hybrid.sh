#!/bin/bash
# Train Hybrid (freq + CodeBERT) experiment
# 与基线保持一致的超参，仅开启加权损失应对类别不平衡
cd "$(dirname "$0")/.."
python code_gnn/main_cli_pretrained.py fit \
    --config configs/config_pretrained.yaml \
    --config configs/config_hybrid_data.yaml \
    --config configs/config_ggnn_hybrid.yaml \
    --data.use_weighted_loss True \
    "$@"

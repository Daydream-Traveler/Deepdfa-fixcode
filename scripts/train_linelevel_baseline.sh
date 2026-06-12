#!/bin/bash
# Train Line-level Baseline (frequency-only) experiment
# 行级漏洞检测基线：仅使用数据流频率特征
cd "$(dirname "$0")/.."
python code_gnn/main_cli.py fit \
    --config configs/config_default.yaml \
    --config configs/config_linelevel_baseline_data.yaml \
    --config configs/config_ggnn_linelevel_baseline.yaml \
    "$@"

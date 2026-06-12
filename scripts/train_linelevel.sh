#!/bin/bash
# Train Line-level (node-level) Hybrid (freq + CodeBERT) experiment
# 行级漏洞检测：对 CFG 中每个节点预测是否为漏洞节点
cd "$(dirname "$0")/.."
python code_gnn/main_cli_pretrained.py fit \
    --config configs/config_pretrained.yaml \
    --config configs/config_linelevel_data.yaml \
    --config configs/config_ggnn_linelevel.yaml \
    "$@"

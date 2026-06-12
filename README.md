# 基于预训练语义嵌入增强的数据流图神经网络漏洞检测

> 课程期末项目 | 选题：基于人工智能的代码漏洞检测

## 项目简介

本项目基于 [DeepDFA](https://github.com/ISU-PAAL/DeepDFA) (ICSE 2024)，探索使用预训练代码模型（CodeBERT）增强数据流图神经网络的节点特征表示，以提升漏洞检测性能。

## 核心思路

DeepDFA 使用**频率编码**（API、Datatype、Literal、Operator）作为 CFG 节点特征。我们提出用 **CodeBERT 预训练语义嵌入** 替换或增强频率编码，验证预训练语义信息对漏洞检测的贡献。

## 项目结构

```
├── code_gnn/                          # 模型代码
│   ├── main_cli.py                    # 基线训练入口（频率编码）
│   ├── main_cli_pretrained.py         # 预训练/混合实验入口
│   ├── my_tb.py                       # TensorBoard 日志
│   ├── periodic_checkpoint.py         # 检查点回调
│   └── models/
│       ├── base_module.py             # 基础模块（训练循环、损失、指标）
│       └── flow_gnn/
│           ├── ggnn.py                # 基线 GGNN（频率编码）
│           └── ggnn_pretrained.py     # 改进 GGNN（预训练/混合编码）★ 核心创新
│
├── sastvd/                            # 数据处理
│   ├── helpers/                       # 数据集加载、Joern 解析等工具
│   └── linevd/
│       ├── graphmogrifier.py          # 图构建（频率特征）
│       ├── embedding_graphmogrifier.py # 图构建（预训练嵌入）★ 新增
│       ├── dataset.py                 # 基线数据集
│       ├── embedding_dataset.py       # 嵌入数据集 ★ 新增
│       ├── datamodule.py              # 基线 DataModule
│       └── embedding_datamodule.py    # 嵌入 DataModule ★ 新增
│
├── configs/                           # 实验配置
│   ├── config_default.yaml            # 训练器、优化器默认配置
│   ├── config_bigvul.yaml             # 基线数据配置
│   ├── config_ggnn.yaml               # 基线模型配置
│   ├── config_pretrained.yaml         # 预训练训练器配置
│   ├── config_pretrained_data.yaml    # 纯CodeBERT数据配置
│   ├── config_hybrid_data.yaml        # 混合编码数据配置
│   ├── config_ggnn_pretrained.yaml    # 纯CodeBERT模型配置
│   ├── config_ggnn_hybrid.yaml        # 混合编码模型配置
│   ├── config_*linelevel*.yaml        # 行级检测配置
│   └── ...
│
├── scripts/                           # 运行脚本
│   ├── train.sh                       # 训练基线（频率编码）
│   ├── train_pretrained.sh            # 训练纯 CodeBERT
│   ├── train_hybrid.sh                # 训练混合编码 ★
│   ├── train_linelevel.sh             # 训练行级混合
│   ├── train_linelevel_baseline.sh    # 训练行级基线
│   ├── precompute_embeddings.py       # 预计算 CodeBERT 嵌入
│   └── extract_node_code.py           # 提取节点代码文本
│
├── environment.yml                    # Conda 环境配置
├── activate.sh                        # 环境激活脚本
└── .gitignore
```

标 ★ 的文件是我们新增或核心修改的代码。

## 三种编码方案

| 方案 | 节点特征 | 维度 | 入口文件 |
|------|---------|------|---------|
| **基线** | 抽象数据流频率编码（4类×32维） | 128 | `main_cli.py` |
| **纯CodeBERT** | CodeBERT [CLS] 嵌入 → 线性投影 | 128 | `main_cli_pretrained.py` |
| **混合** | 频率编码 ⊕ CodeBERT 投影 | 256 | `main_cli_pretrained.py` |

## 实验结果

| 编码方式 | Accuracy | Precision | Recall | F1 |
|----------|----------|-----------|--------|-----|
| 基线（频率编码） | 0.9819 | 0.5368 | 0.9044 | 0.6737 |
| 纯 CodeBERT | 0.8322 | 0.0761 | 0.6382 | 0.1360 |
| 混合（频率⊕CodeBERT） | 0.9820 | 0.5389 | 0.9121 | **0.6775** |

**核心发现**：数据流频率特征是漏洞检测的关键信号，通用预训练语义嵌入在 embedding 级融合下贡献有限。

## 运行方式

```bash
# 1. 创建环境
conda env create -f environment.yml
conda activate deepdfa

# 2. 基线训练
cd DDFA  # 或项目根目录
python code_gnn/main_cli.py fit --config configs/config_default.yaml --config configs/config_bigvul.yaml --config configs/config_ggnn.yaml

# 3. 预计算 CodeBERT 嵌入（首次需要）
python scripts/precompute_embeddings.py

# 4. 混合编码训练
python code_gnn/main_cli_pretrained.py fit \
    --config configs/config_pretrained.yaml \
    --config configs/config_hybrid_data.yaml \
    --config configs/config_ggnn_hybrid.yaml \
    --data.use_weighted_loss True
```

## 关键代码说明

### `ggnn_pretrained.py` — 混合编码模型

核心修改点：
- `embedding_type="pretrained"`：纯 CodeBERT 嵌入 → 128维
- `embedding_type="hybrid"`：频率编码（128维）⊕ CodeBERT投影（128维）→ 256维
- GGNN 消息传递后拼接输入嵌入，通过 GlobalAttentionPooling 得到图级表示

### `embedding_graphmogrifier.py` — 图+嵌入构建

- hybrid 模式：复用原始 `get_graphs()` 加载频率特征，再叠加预训练嵌入
- pretrained-only 模式：只加载图结构和漏洞标签，再叠加嵌入

### `base_module.py` — 训练逻辑

- `get_label()`: 支持 `label_style="graph"`（函数级）和 `"node"`（行级）
- `BCEWithLogitsLoss(pos_weight=...)`: 加权损失处理类别不平衡
- `resample()`: 节点级 undersampling

## 参考文献

- DeepDFA: Steenhoek et al., "Dataflow Analysis-Inspired Deep Learning for Efficient Vulnerability Detection", ICSE 2024
- LineVul: Fu & Tantithamthavorn, "A Transformer-based Line-Level Vulnerability Prediction", MSR 2022
- CodeBERT: Feng et al., "CodeBERT: A Pre-Trained Model for Programming and Natural Languages", EMNLP 2020

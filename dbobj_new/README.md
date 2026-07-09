# 面向数据治理的数据元智能识别方法

融合双流编码、图结构学习与强化学习的实验研究

## 项目结构

```
data/                       # 数据模块
  selfgen/                  # 实际数据集文件
    chinook_schema.json     # Chinook数据库Schema
    northwind_schema.json   # Northwind数据库Schema
    bd_new_schema.json      # bd_new企业数据库Schema
  preprocessing.py          # 数据预处理 (Meta-Entity, 统计特征, 标签编码)
  synthetic_dataset.py      # 合成数据集生成与分割
  real_dataset_importer.py  # 真实数据集导入 (Chinook, Northwind, bd_new)

model/                      # 模型模块
  dual_encoder.py           # 双流编码器 (BERT + TabNet)
  semantic_labeler.py       # 语义标注器 (技术标签 + 语义标签)
  feature_aggregator.py     # GNN结构特征提取与图构建
  mlp_gnn_hybrid.py         # MLP-GNN Hybrid特征融合
  rl_agent.py               # DQN强化学习动态调权
  meta_object_recognizer.py # 主模型编排

experiment/                 # 实验模块
  dataset.py                # 实验数据集封装
  metrics.py                # 评估指标 (Acc/Rec/F1/Latency/Reward)
  baselines.py              # 基线方法 (规则匹配/BERT-Only/固定权重)
  ablation.py               # 消融实验 (5种变体)
  runner.py                 # 实验主运行器
  real_data_experiment.py   # 真实数据实验
  run_combined.py           # Chinook+Northwind组合实验
  run_combined_dl.py        # 三库合并深度学习实验

config/                     # 配置文件
  config.py                 # 全局超参数配置

output/                     # 输出
  research_paper.md         # 中文论文
  research_paper_en.md      # 英文论文
  figures/                  # 论文图表 (fig1–fig6)
  results/                  # 实验结果
```

## 快速开始

### 安装依赖

```bash
pip install torch numpy pandas
```

### 运行实验

```bash
# 规则匹配基线 + 标签分布分析 (Chinook + Northwind + bd_new)
python experiment/run_combined.py

# 深度学习全量实验 (含BERT-Only, 固定权重, 完整模型)
python experiment/run_combined_dl.py
```

## 实验设计

### 数据集

| 数据集 | 领域 | 表数 | 字段数 |
|--------|:----:|:----:|:------:|
| Chinook | 数字媒体 | 11 | 64 |
| Northwind | 订单管理 | 7 | 72 |
| bd_new | 企业API | 93 | 1266 |
| **合计** | — | **111** | **1402** |

### 对比基线

| 方法 | 说明 |
|------|------|
| 规则匹配法 | 关键词/正则表达式字段名模式匹配 |
| BERT-Only | 仅BERT编码器, 不含TabNet与特征融合 |
| 固定权重法 | 完整架构, 权重固定为等值分配 (各1/3) |

### 消融变体

| 变体 | GNN | DQN | 对比学习 | Few-Shot |
|------|:---:|:---:|:-------:|:--------:|
| 完整模型 | ✓ | ✓ | ✓ | ✓ |
| 移除GNN | ✗ | ✓ | ✓ | ✓ |
| 移除RL(DQN) | ✓ | ✗ | ✓ | ✓ |
| 移除对比学习 | ✓ | ✓ | ✗ | ✓ |
| w/o Few-Shot | ✓ | ✓ | ✓ | ✗ |
| 仅MLP | ✗ | ✗ | ✓ | ✓ |

## 核心实验结果

| 方法 | Chinook+Northwind (136字段) | 三库合并 (1402字段) |
|------|:---------------------------:|:-------------------:|
| 规则匹配法 | 85.71% | 77.01% |
| BERT-Only | 42.86% | 47.87% |
| 固定权重法 | 50.00% | 55.45% |
| **本文方法** | **50.00%** | **55.45%** |
| 本文方法时延 | 464.67 ms | 1219.94 ms |

## 消融实验关键发现

- **GCN**: 移除后时延+162.56 ms, 准确率-7.14 pp (影响最大)
- **DQN**: 移除后准确率-10.71 pp (降幅最大)
- **Few-Shot**: 移除后准确率-10.71 pp
- **对比学习**: 移除后时延+60.74 ms, 准确率不变

"""
全局配置文件 
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional

# ========== 路径配置 ==========
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
MODEL_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")

for _d in [OUTPUT_DIR, MODEL_DIR, FIGURES_DIR, RESULTS_DIR]:
    os.makedirs(_d, exist_ok=True)


# ========== 数据配置 ==========
@dataclass
class DataConfig:
    """数据集配置"""

    # 场景列表
    scenarios: List[str] = field(
        default_factory=lambda: ["finance", "ecommerce", "medical"]
    )
    # 每个场景的表数量
    tables_per_scenario: int = 20
    # 每张表的字段数范围
    fields_per_table_range: tuple = (5, 20)
    # 训练/验证/测试 分割比例
    split_ratios: tuple = (0.7, 0.15, 0.15)
    # 少样本数量
    few_shot_samples: int = 50
    # 随机种子
    seed: int = 42
    # 标签噪声比例
    label_noise: float = 0.05


# ========== 双流编码器配置 ==========
@dataclass
class DualEncoderConfig:
    """BERT + TabNet 双流编码器配置"""

    # BERT 配置
    bert_model_name: str = "bert-base-uncased"
    bert_max_length: int = 128
    bert_hidden_size: int = 768
    bert_dropout: float = 0.1

    # TabNet 配置 (简化版)
    tabnet_input_dim: int = 64
    tabnet_hidden_dim: int = 256
    tabnet_output_dim: int = 128
    tabnet_num_layers: int = 3

    # 融合层
    fusion_hidden_dim: int = 512
    fusion_output_dim: int = 256
    fusion_dropout: float = 0.2


# ========== 语义标注器配置 ==========
@dataclass
class SemanticLabelerConfig:
    """多模态语义标注模型配置"""

    # 技术标签类别
    tech_label_names: List[str] = field(
        default_factory=lambda: [
            "STRING",
            "INTEGER",
            "FLOAT",
            "DATE",
            "TIMESTAMP",
            "BOOLEAN",
            "BIGINT",
            "DECIMAL",
        ]
    )
    # 业务语义标签类别（示例）
    sem_label_names: List[str] = field(
        default_factory=lambda: [
            "客户姓名",
            "客户编号",
            "客户地址",
            "联系电话",
            "邮箱地址",
            "订单编号",
            "订单金额",
            "订单日期",
            "订单状态",
            "产品名称",
            "产品编号",
            "产品分类",
            "产品单价",
            "库存数量",
            "交易金额",
            "交易时间",
            "交易流水号",
            "身份证号",
            "出生日期",
            "性别",
            "民族",
            "部门名称",
            "岗位名称",
            "员工编号",
            "入职日期",
            "合同编号",
            "合同金额",
            "合同日期",
            "合同状态",
            "供应商名称",
            "供应商编号",
            "日志时间",
            "操作类型",
            "操作人",
            "IP地址",
            "其他",
        ]
    )
    # 标签嵌入维度
    label_embed_dim: int = 128
    # 分类器隐藏层
    classifier_hidden_dims: List[int] = field(default_factory=lambda: [512, 256])
    # 温度系数 (用于对比学习)
    temperature: float = 0.07
    # 少样本学习适配层维度
    few_shot_adapt_dim: int = 64


# ========== 特征聚合器配置 ==========
@dataclass
class FeatureAggregatorConfig:
    """特征聚合模块配置"""

    # 统计特征维度
    stat_feature_dim: int = 16
    # GNN 配置
    gnn_input_dim: int = 128
    gnn_hidden_dim: int = 256
    gnn_output_dim: int = 128
    gnn_num_layers: int = 2
    gnn_dropout: float = 0.2
    # MLP-GNN Hybrid 融合配置
    hybrid_hidden_dim: int = 256
    hybrid_output_dim: int = 128
    hybrid_dropout: float = 0.2


# ========== RL 强化学习配置 ==========
@dataclass
class RLConfig:
    """Deep Q-Network 配置"""

    # 状态维度: [准确率, 召回率, 时延]
    state_dim: int = 3
    # 动作空间: 三个特征的权重 (离散化)
    action_dim: int = 27  # 3个权重, 每个3种离散值 -> 3^3
    # DQN 网络
    hidden_dim: int = 128
    # 训练参数
    learning_rate: float = 1e-3
    gamma: float = 0.95  # 折扣因子
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.995
    buffer_capacity: int = 10000
    batch_size: int = 64
    target_update_freq: int = 10
    # 奖励函数系数
    reward_alpha: float = 1.0  # 准确率系数
    reward_beta: float = 0.8  # 召回率系数
    reward_gamma: float = 0.1  # 时延惩罚系数


# ========== 实验配置 ==========
@dataclass
class ExperimentConfig:
    """实验配置"""

    # 训练轮数
    num_epochs: int = 100
    # 批大小
    batch_size: int = 32
    # 学习率
    learning_rate: float = 2e-5
    # 权重衰减
    weight_decay: float = 1e-5
    # 早停 patience
    early_stop_patience: int = 10
    # 设备
    device: str = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    # 是否使用混合精度
    use_amp: bool = True
    # 日志间隔
    log_interval: int = 10
    # 验证间隔
    eval_interval: int = 1


# ========== 合并配置 ==========
@dataclass
class Config:
    """全局配置"""

    data: DataConfig = field(default_factory=DataConfig)
    dual_encoder: DualEncoderConfig = field(default_factory=DualEncoderConfig)
    semantic_labeler: SemanticLabelerConfig = field(
        default_factory=SemanticLabelerConfig
    )
    feature_aggregator: FeatureAggregatorConfig = field(
        default_factory=FeatureAggregatorConfig
    )
    rl: RLConfig = field(default_factory=RLConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    # 实验名称
    experiment_name: str = "meta_object_recognition_v1"
    # 输出目录
    output_dir: str = OUTPUT_DIR
    model_dir: str = MODEL_DIR
    figures_dir: str = FIGURES_DIR
    results_dir: str = RESULTS_DIR


# 全局配置实例
cfg = Config()

"""
数据预处理模块 

将原始元数据统一映射为 Meta-Entity 结构，并通过双流编码器处理。
"""

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from config.config import cfg

# ============================================================
# 数据结构定义
# ============================================================


@dataclass
class FieldMeta:
    """单个字段的元数据 (Meta-Entity 结构)"""

    table_name: str
    field_name: str
    data_type: str  # 原始数据类型
    comment: str  # 字段注释
    sample_values: List[str]  # 样例值
    is_primary_key: bool = False
    is_foreign_key: bool = False
    foreign_ref_table: Optional[str] = None
    foreign_ref_field: Optional[str] = None
    # 统计信息
    null_count: int = 0
    distinct_count: int = 0
    total_count: int = 0

    @property
    def null_ratio(self) -> float:
        if self.total_count == 0:
            return 0.0
        return self.null_count / self.total_count

    @property
    def unique_ratio(self) -> float:
        if self.total_count == 0:
            return 0.0
        return self.distinct_count / self.total_count


@dataclass
class TableMeta:
    """表的元数据"""

    table_name: str
    schema_name: str = "public"
    fields: List[FieldMeta] = field(default_factory=list)
    source_type: str = "database"  # database, api, file
    etl_log: Optional[str] = None  # ETL 作业日志
    business_domain: str = "general"  # 业务域


@dataclass
class MetaEntity:
    """
    统一 Meta-Entity 结构 
    将所有异构数据源映射为统一形式
    """

    table_name: str
    field_name: str
    field_meta: FieldMeta
    # 原始数据类型
    raw_type: str
    # 以下由模型填充
    tech_label: Optional[str] = None  # T_type
    tech_label_probs: Optional[np.ndarray] = None
    sem_label: Optional[str] = None  # T_sem
    sem_label_probs: Optional[np.ndarray] = None
    # 特征向量
    text_embedding: Optional[np.ndarray] = None
    stat_features: Optional[np.ndarray] = None
    struct_features: Optional[np.ndarray] = None
    fused_features: Optional[np.ndarray] = None
    # 真实标签 (Ground Truth)
    true_tech_label: Optional[str] = None
    true_sem_label: Optional[str] = None

    @property
    def text_input(self) -> str:
        """构建文本输入: 字段名 + 注释 + 样例值"""
        samples_str = " | ".join(str(s) for s in self.field_meta.sample_values[:5])
        return f"{self.field_name} [SEP] {self.field_meta.comment} [SEP] {samples_str}"


# ============================================================
# 数值特征计算
# ============================================================


def compute_stat_features(entities: List[MetaEntity]) -> Dict[str, np.ndarray]:
    """
    计算统计特征 F_stat

    特征包括: 均值, 方差, 偏度, 峰度, 缺失率, 唯一值比例
    并对每个业务语义标签类别计算这些统计量
    """
    # 汇集所有字段的统计信息
    null_ratios = []
    unique_ratios = []
    field_lengths = []
    numeric_means = []
    numeric_stds = []

    for ent in entities:
        meta = ent.field_meta
        null_ratios.append(meta.null_ratio)
        unique_ratios.append(meta.unique_ratio)
        field_lengths.append(len(meta.field_name))
        # 尝试从样例值提取数值特征
        numeric_vals = []
        for sv in meta.sample_values[:20]:
            try:
                numeric_vals.append(float(sv))
            except (ValueError, TypeError):
                pass
        if numeric_vals:
            numeric_means.append(np.mean(numeric_vals))
            numeric_stds.append(np.std(numeric_vals) if len(numeric_vals) > 1 else 0.0)
        else:
            numeric_means.append(0.0)
            numeric_stds.append(0.0)

    features = np.column_stack(
        [
            np.array(null_ratios),
            np.array(unique_ratios),
            np.array(field_lengths),
            np.array(numeric_means),
            np.array(numeric_stds),
        ]
    )

    # 如果配置需要更多维度，进行填充
    target_dim = cfg.feature_aggregator.stat_feature_dim
    if features.shape[1] < target_dim:
        padding = np.zeros((features.shape[0], target_dim - features.shape[1]))
        features = np.hstack([features, padding])
    elif features.shape[1] > target_dim:
        features = features[:, :target_dim]

    # 归一化
    feat_mean = np.mean(features, axis=0, keepdims=True)
    feat_std = np.std(features, axis=0, keepdims=True) + 1e-8
    features = (features - feat_mean) / feat_std

    return {ent.field_meta.field_name: features[i] for i, ent in enumerate(entities)}


# ============================================================
# 标签编码器
# ============================================================


class LabelEncoder:
    """技术标签和业务语义标签的编码器"""

    def __init__(self):
        # 技术标签
        self.tech_labels = cfg.semantic_labeler.tech_label_names
        self.tech_to_id = {lbl: idx for idx, lbl in enumerate(self.tech_labels)}
        self.id_to_tech = {idx: lbl for idx, lbl in enumerate(self.tech_labels)}

        # 业务语义标签
        self.sem_labels = cfg.semantic_labeler.sem_label_names
        self.sem_to_id = {lbl: idx for idx, lbl in enumerate(self.sem_labels)}
        self.id_to_sem = {idx: lbl for idx, lbl in enumerate(self.sem_labels)}

    @property
    def num_tech_labels(self) -> int:
        return len(self.tech_labels)

    @property
    def num_sem_labels(self) -> int:
        return len(self.sem_labels)

    def encode_tech(self, label: str) -> int:
        return self.tech_to_id.get(label, 0)

    def decode_tech(self, idx: int) -> str:
        return self.id_to_tech.get(idx, "UNKNOWN")

    def encode_sem(self, label: str) -> int:
        return self.sem_to_id.get(label, len(self.sem_labels) - 1)  # "其他"为默认

    def decode_sem(self, idx: int) -> str:
        return self.id_to_sem.get(idx, "其他")


# ============================================================
# 文本预处理
# ============================================================


class TextPreprocessor:
    """文本预处理 —— 用于BERT输入"""

    def __init__(self, max_length: int = 128):
        self.max_length = max_length
        # 简化的 tokenizer (实际应用中替换为 HuggingFace tokenizer)
        self.vocab_size = 30522  # BERT vocab size

    def clean_text(self, text: str) -> str:
        """清洗文本"""
        text = str(text).lower().strip()
        # 替换 CamelCase 为下划线分隔
        text = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", text)
        text = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", text)
        text = text.replace("_", " ")
        # 去除多余空白
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def build_input_text(
        self, field_name: str, comment: str, sample_values: List[str]
    ) -> str:
        """构建BERT输入文本"""
        fn_clean = self.clean_text(field_name)
        cm_clean = self.clean_text(comment) if comment else "no comment"
        sv_clean = " | ".join([str(s)[:50] for s in sample_values[:3]])
        sv_clean = self.clean_text(sv_clean) if sv_clean else "no sample"

        return f"[CLS] {fn_clean} [SEP] {cm_clean} [SEP] {sv_clean} [SEP]"

    def tokenize(self, text: str) -> Dict[str, torch.Tensor]:
        """
        简化的 tokenization (实际项目中替换为 transformers.BertTokenizer)
        返回 input_ids 和 attention_mask
        """
        # 这里实现一个简单的字符级 tokenization 用于演示
        # 实际应用中应该使用 HuggingFace 的 BertTokenizer
        words = text.split()
        # 模拟 token IDs（实际用 BertTokenizer）
        input_ids = [101]  # [CLS]
        for w in words:
            # 简单哈希模拟 token ID
            tid = (hash(w) % (self.vocab_size - 100)) + 100
            input_ids.append(tid)
        input_ids.append(102)  # [SEP]

        # 截断或填充
        if len(input_ids) > self.max_length:
            input_ids = input_ids[: self.max_length - 1] + [102]
        attention_mask = [1] * len(input_ids)
        while len(input_ids) < self.max_length:
            input_ids.append(0)  # [PAD]
            attention_mask.append(0)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long).unsqueeze(0),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long).unsqueeze(
                0
            ),
        }

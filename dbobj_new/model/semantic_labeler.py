"""
多模态语义标注模型

接收双流编码器的输出，生成两种标签：
- T_type (技术标签): 数据类型 (STRING, INTEGER, FLOAT, DATE, ...)
- T_sem (业务语义标签): 业务含义 (客户姓名, 订单金额, ...)

支持：
1. 有监督分类
2. 对比学习增强
3. 少样本适配
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config.config import cfg
from model.dual_encoder import DualStreamFusionEncoder

# ============================================================
# 多模态语义标注模型
# ============================================================


class MultiModalSemanticLabeler(nn.Module):
    """
    多模态语义标注模型 (Multi-modal Semantic Annotation Model)

    - 对每个 Meta-Entity 结构生成 T_type (技术标签)
    - 对每个 Meta-Entity 结构生成 T_sem (业务语义标签)

    架构:
    1. 共享编码层 (DualStreamFusionEncoder)
    2. 技术标签分类头 (T_type head)
    3. 业务语义标签分类头 (T_sem head)
    4. 标签嵌入投影层 (用于对比学习)
    """

    def __init__(self, config=None):
        super().__init__()
        cfg_sem = config or cfg.semantic_labeler
        cfg_dual = config or cfg.dual_encoder

        # 双流编码器
        self.encoder = DualStreamFusionEncoder(config)

        # 编码器输出维度
        encoder_dim = cfg_dual.fusion_output_dim

        # 技术标签分类头 (T_type)
        tech_classifier = []
        prev_dim = encoder_dim
        for hidden_dim in cfg_sem.classifier_hidden_dims:
            tech_classifier.extend(
                [
                    nn.Linear(prev_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(cfg_dual.fusion_dropout),
                ]
            )
            prev_dim = hidden_dim
        tech_classifier.append(nn.Linear(prev_dim, len(cfg_sem.tech_label_names)))
        self.tech_classifier = nn.Sequential(*tech_classifier)

        # 业务语义标签分类头 (T_sem)
        sem_classifier = []
        prev_dim = encoder_dim
        for hidden_dim in cfg_sem.classifier_hidden_dims:
            sem_classifier.extend(
                [
                    nn.Linear(prev_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(cfg_dual.fusion_dropout),
                ]
            )
            prev_dim = hidden_dim
        sem_classifier.append(nn.Linear(prev_dim, len(cfg_sem.sem_label_names)))
        self.sem_classifier = nn.Sequential(*sem_classifier)

        # 标签嵌入 (用于对比学习和标签语义理解)
        self.tech_label_embedding = nn.Embedding(
            len(cfg_sem.tech_label_names), cfg_sem.label_embed_dim
        )
        self.sem_label_embedding = nn.Embedding(
            len(cfg_sem.sem_label_names), cfg_sem.label_embed_dim
        )

        # 标签投影 (与编码器输出对齐)
        self.label_proj = nn.Linear(cfg_sem.label_embed_dim, encoder_dim)

        # 温度系数
        self.temperature = cfg_sem.temperature

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        stat_features: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            input_ids: (batch_size, seq_len)
            attention_mask: (batch_size, seq_len)
            stat_features: (batch_size, stat_dim)

        Returns:
            Dict 包含所有输出
        """
        # 共享编码
        enc_out = self.encoder(input_ids, attention_mask, stat_features)
        features = enc_out["output"]  # (batch, encoder_dim)

        # 技术标签分类
        tech_logits = self.tech_classifier(features)  # (batch, n_tech_labels)
        tech_probs = F.softmax(tech_logits, dim=-1)

        # 业务语义标签分类
        sem_logits = self.sem_classifier(features)  # (batch, n_sem_labels)
        sem_probs = F.softmax(sem_logits, dim=-1)

        return {
            "features": features,
            "few_shot_features": enc_out["few_shot_features"],
            "tech_logits": tech_logits,
            "tech_probs": tech_probs,
            "sem_logits": sem_logits,
            "sem_probs": sem_probs,
            "bert_features": enc_out["bert_features"],
            "tabnet_features": enc_out["tabnet_features"],
        }

    def compute_label_contrastive_loss(
        self,
        features: torch.Tensor,
        tech_labels: torch.Tensor,
        sem_labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        标签对比学习损失
        让编码特征与对应的标签嵌入更接近

        Args:
            features: (batch_size, encoder_dim)
            tech_labels: (batch_size,) 技术标签ID
            sem_labels: (batch_size,) 业务语义标签ID

        Returns:
            对比损失
        """
        # 获取标签嵌入
        tech_emb = self.label_proj(self.tech_label_embedding(tech_labels))
        sem_emb = self.label_proj(self.sem_label_embedding(sem_labels))

        # 归一化
        features_norm = F.normalize(features, dim=1)
        tech_emb_norm = F.normalize(tech_emb, dim=1)
        sem_emb_norm = F.normalize(sem_emb, dim=1)

        # 特征与标签嵌入的相似度
        tech_sim = torch.mm(features_norm, tech_emb_norm.T) / self.temperature
        sem_sim = torch.mm(features_norm, sem_emb_norm.T) / self.temperature

        # 正样本: 对角线
        batch_size = features.size(0)
        labels = torch.arange(batch_size, device=features.device)

        tech_loss = F.cross_entropy(tech_sim, labels)
        sem_loss = F.cross_entropy(sem_sim, labels)

        return tech_loss + sem_loss

    def get_predictions(
        self, tech_probs: torch.Tensor, sem_probs: torch.Tensor
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取预测标签

        Returns:
            (tech_preds, sem_preds): 预测标签索引数组
        """
        tech_preds = torch.argmax(tech_probs, dim=-1).cpu().numpy()
        sem_preds = torch.argmax(sem_probs, dim=-1).cpu().numpy()
        return tech_preds, sem_preds


# ============================================================
# 简化版：仅使用单流编码的快速标注器 (用于对比实验)
# ============================================================


class SingleStreamLabeler(nn.Module):
    """
    单流编码标注器（对比实验用）
    仅使用 BERT 编码，不使用 TabNet 和特征融合
    """

    def __init__(self, config=None):
        super().__init__()
        from model.dual_encoder import SimpleBERTEncoder

        cfg_sem = config or cfg.semantic_labeler
        cfg_dual = config or cfg.dual_encoder

        # 仅 BERT
        self.bert_encoder = SimpleBERTEncoder(config)
        encoder_dim = cfg_dual.bert_hidden_size

        # 技术标签分类头
        self.tech_classifier = nn.Linear(encoder_dim, len(cfg_sem.tech_label_names))

        # 业务语义标签分类头
        self.sem_classifier = nn.Linear(encoder_dim, len(cfg_sem.sem_label_names))

    def forward(self, input_ids, attention_mask, stat_features=None):
        # 仅使用 BERT
        features = self.bert_encoder(input_ids, attention_mask)

        tech_logits = self.tech_classifier(features)
        sem_logits = self.sem_classifier(features)

        return {
            "features": features,
            "tech_logits": tech_logits,
            "tech_probs": F.softmax(tech_logits, dim=-1),
            "sem_logits": sem_logits,
            "sem_probs": F.softmax(sem_logits, dim=-1),
        }

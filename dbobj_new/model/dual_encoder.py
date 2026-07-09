"""
双流编码器 

核心：BERT-Base + TabNet 双流架构
- BERT分支：处理字段名、注释、样例值拼接后的文本序列
- TabNet分支：处理数值型统计特征
- 融合层：Transformer融合两路特征
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config.config import cfg

# ============================================================
# 简化的 BERT 编码器
# ============================================================


class SimpleBERTEncoder(nn.Module):
    """
    简化的 BERT 编码器
    实际部署时替换为 transformers.BertModel
    """

    def __init__(self, config=None):
        super().__init__()
        cfg_enc = config or cfg.dual_encoder

        self.hidden_size = cfg_enc.bert_hidden_size
        self.max_length = cfg_enc.bert_max_length
        self.dropout = nn.Dropout(cfg_enc.bert_dropout)

        # 词嵌入 (简化: 用 nn.Embedding 代替)
        vocab_size = 30522
        self.token_embedding = nn.Embedding(vocab_size, self.hidden_size, padding_idx=0)
        self.position_embedding = nn.Embedding(self.max_length, self.hidden_size)
        self.token_type_embedding = nn.Embedding(2, self.hidden_size)

        # Transformer Encoder Layer (简化: 2层)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_size,
            nhead=8,
            dim_feedforward=3072,
            dropout=cfg_enc.bert_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)

        # LayerNorm
        self.ln = nn.LayerNorm(self.hidden_size)

        # 位置ID缓存
        self.register_buffer(
            "position_ids",
            torch.arange(self.max_length).expand((1, -1)),
        )

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            input_ids: (batch_size, seq_len)
            attention_mask: (batch_size, seq_len)

        Returns:
            pooled_output: (batch_size, hidden_size)
        """
        batch_size, seq_len = input_ids.shape

        # Token embeddings
        token_emb = self.token_embedding(input_ids)

        # Position embeddings
        position_ids = self.position_ids[:, :seq_len]
        pos_emb = self.position_embedding(position_ids)

        # Token type embeddings (全部为0: 单句)
        type_ids = torch.zeros_like(input_ids)
        type_emb = self.token_type_embedding(type_ids)

        # 合并
        emb = token_emb + pos_emb + type_emb
        emb = self.ln(emb)

        # Transformer Encoder
        # 创建 attention mask (padding mask)
        src_key_padding_mask = attention_mask == 0

        output = self.encoder(
            emb,
            src_key_padding_mask=src_key_padding_mask,
        )

        # [CLS] token (第一个token) 作为句子表示
        pooled = output[:, 0, :]
        pooled = self.dropout(pooled)

        return pooled


# ============================================================
# 简化的 TabNet 编码器
# ============================================================


class SimpleTabNetEncoder(nn.Module):
    """
    简化的 TabNet 编码器
    用于处理统计特征等数值型输入

    本文的 TabNet 结构，用于处理结构化/数值型数据
    """

    def __init__(self, input_dim: int = None, config=None):
        super().__init__()
        cfg_enc = config or cfg.dual_encoder

        input_dim = input_dim or cfg_enc.tabnet_input_dim
        hidden_dim = cfg_enc.tabnet_hidden_dim
        output_dim = cfg_enc.tabnet_output_dim
        num_layers = cfg_enc.tabnet_num_layers

        # Feature transformer (简化版)
        self.input_bn = nn.BatchNorm1d(input_dim)

        self.feature_layers = nn.ModuleList()
        for i in range(num_layers):
            self.feature_layers.append(
                nn.Sequential(
                    nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                )
            )

        # 注意力 (简化)
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Softmax(dim=1),
        )

        # 输出投影
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, input_dim) 统计特征

        Returns:
            (batch_size, output_dim) TabNet编码特征
        """
        x = self.input_bn(x)

        residual = None
        for layer in self.feature_layers:
            out = layer(x)
            if residual is not None:
                # 注意力门控
                attn = self.attention(out)
                out = attn * out + (1 - attn) * residual
            residual = out
            x = out

        output = self.output_proj(x)
        return output


# ============================================================
# 双流融合编码器
# ============================================================


class DualStreamFusionEncoder(nn.Module):
    """
    双流编码器 (BERT + TabNet)

    流程:
    1. BERT 编码文本输入 (字段名+注释+样例值)
    2. TabNet 编码统计特征
    3. Transformer 融合层合并两路特征
    """

    def __init__(self, config=None):
        super().__init__()
        cfg_enc = config or cfg.dual_encoder

        # BERT 分支
        self.bert_encoder = SimpleBERTEncoder(config)

        # TabNet 分支
        self.tabnet_encoder = SimpleTabNetEncoder(
            input_dim=cfg_enc.tabnet_input_dim,
            config=config,
        )

        # 统计特征投影 (从实际维度映射到TabNet输入维度)
        self.stat_proj = nn.Linear(
            cfg.feature_aggregator.stat_feature_dim, cfg_enc.tabnet_input_dim
        )

        # 特征维度对齐投影
        self.bert_proj = nn.Linear(cfg_enc.bert_hidden_size, cfg_enc.fusion_hidden_dim)
        self.tabnet_proj = nn.Linear(
            cfg_enc.tabnet_output_dim, cfg_enc.fusion_hidden_dim
        )

        # Transformer 融合层
        fusion_layer = nn.TransformerEncoderLayer(
            d_model=cfg_enc.fusion_hidden_dim,
            nhead=4,
            dim_feedforward=cfg_enc.fusion_hidden_dim * 2,
            dropout=cfg_enc.fusion_dropout,
            activation="gelu",
            batch_first=True,
        )
        self.fusion_transformer = nn.TransformerEncoder(fusion_layer, num_layers=2)

        # 输出层
        self.output_layer = nn.Sequential(
            nn.Linear(cfg_enc.fusion_hidden_dim, cfg_enc.fusion_output_dim),
            nn.LayerNorm(cfg_enc.fusion_output_dim),
            nn.Dropout(cfg_enc.fusion_dropout),
        )

        # 少样本学习适配层 (Lightweight adaptation layer for Few-Shot)
        self.few_shot_adapter = nn.Sequential(
            nn.Linear(
                cfg_enc.fusion_output_dim, cfg.semantic_labeler.few_shot_adapt_dim
            ),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        stat_features: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            input_ids: BERT输入IDs (batch_size, seq_len)
            attention_mask: BERT注意力掩码 (batch_size, seq_len)
            stat_features: 统计特征 (batch_size, stat_dim)

        Returns:
            Dict 包含各层特征
        """
        # BERT 编码
        bert_out = self.bert_encoder(input_ids, attention_mask)
        bert_feat = self.bert_proj(bert_out)  # (batch, fusion_hidden)

        # TabNet 编码 (先投影到TabNet输入维度)
        stat_projected = self.stat_proj(stat_features)
        tabnet_out = self.tabnet_encoder(stat_projected)
        tabnet_feat = self.tabnet_proj(tabnet_out)  # (batch, fusion_hidden)

        # 堆叠为序列: [BERT, TabNet]
        fused_seq = torch.stack(
            [bert_feat, tabnet_feat], dim=1
        )  # (batch, 2, fusion_hidden)

        # Transformer 融合
        fused_out = self.fusion_transformer(fused_seq)  # (batch, 2, fusion_hidden)
        # 取均值池化
        fused_pooled = fused_out.mean(dim=1)  # (batch, fusion_hidden)

        # 最终输出
        output = self.output_layer(fused_pooled)  # (batch, fusion_output_dim)

        # 少样本适配特征
        few_shot_feat = self.few_shot_adapter(output)

        return {
            "bert_features": bert_feat,
            "tabnet_features": tabnet_feat,
            "fused_features": fused_out,
            "output": output,
            "few_shot_features": few_shot_feat,
        }


# ============================================================
# 对比学习辅助模块
# ============================================================


class ContrastiveLoss(nn.Module):
    """
    对比学习损失 (NT-Xent)
    用于增强少样本学习能力
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (batch_size, feat_dim)
            labels: (batch_size,) 类别标签

        Returns:
            对比损失
        """
        batch_size = features.size(0)
        features = F.normalize(features, dim=1)

        # 相似度矩阵
        sim = torch.mm(features, features.T) / self.temperature

        # 正样本掩码 (相同类别)
        label_eq = labels.unsqueeze(0) == labels.unsqueeze(1)  # (batch, batch)
        # 移除自身
        mask = label_eq.float()
        mask.fill_diagonal_(0)

        # 分母: 所有负样本 + 正样本
        exp_sim = torch.exp(sim)
        denom = exp_sim.sum(dim=1, keepdim=True)

        # 分子: 正样本
        numer = (exp_sim * mask).sum(dim=1)

        # 避免除零
        loss = -torch.log(numer / (denom + 1e-8) + 1e-8)
        loss = loss.mean()

        return loss

"""
MLP-GNN Hybrid 融合模型

将统计特征向量 F_stat 与结构特征向量 F_struct 融合为统一特征向量 F_obj。

融合策略:
1. 拼接 (Concatenation)
2. 门控融合 (Gated Fusion) - 自动学习各模态权重
3. 多头交叉注意力 (Multi-head Cross Attention)
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config.config import cfg

# ============================================================
# 门控融合层
# ============================================================


class GatedFusionLayer(nn.Module):
    """
    门控融合层
    自动学习统计特征和结构特征的融合权重
    """

    def __init__(self, dim_stat: int, dim_struct: int, hidden_dim: int = 128):
        super().__init__()
        self.dim_stat = dim_stat
        self.dim_struct = dim_struct

        # 门控机制: 计算融合权重
        self.gate_network = nn.Sequential(
            nn.Linear(dim_stat + dim_struct, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
            nn.Softmax(dim=-1),
        )

        # 特征变换
        self.stat_transform = nn.Linear(dim_stat, hidden_dim)
        self.struct_transform = nn.Linear(dim_struct, hidden_dim)

    def forward(
        self, f_stat: torch.Tensor, f_struct: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            f_stat: (batch, dim_stat)
            f_struct: (batch, dim_struct)

        Returns:
            (fused_feature, gate_weights)
        """
        # 对齐维度
        f_stat_t = self.stat_transform(f_stat)
        f_struct_t = self.struct_transform(f_struct)

        # 计算门控权重
        concat = torch.cat([f_stat, f_struct], dim=-1)
        gates = self.gate_network(concat)  # (batch, 2)
        w_stat = gates[:, 0:1]
        w_struct = gates[:, 1:2]

        # 加权融合
        fused = w_stat * f_stat_t + w_struct * f_struct_t

        return fused, gates


# ============================================================
# MLP-GNN Hybrid 融合模型 (完整实现)
# ============================================================


class MLPGNNHybrid(nn.Module):
    """
    MLP-GNN Hybrid 模型

    架构:
    1. 统计特征提取器 (MLP)
    2. 结构特征提取器 (GNN)
    3. 门控融合层
    4. 统一特征投影层 -> F_obj
    """

    def __init__(self, config=None):
        super().__init__()
        cfg_fa = config or cfg.feature_aggregator

        # 统计特征 MLP
        self.stat_mlp = nn.Sequential(
            nn.Linear(cfg_fa.stat_feature_dim, cfg_fa.hybrid_hidden_dim),
            nn.LayerNorm(cfg_fa.hybrid_hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg_fa.hybrid_dropout),
            nn.Linear(cfg_fa.hybrid_hidden_dim, cfg_fa.hybrid_hidden_dim // 2),
            nn.LayerNorm(cfg_fa.hybrid_hidden_dim // 2),
            nn.ReLU(),
        )

        # 语义特征投影到GNN输入维度
        # Direct input from dual encoder (256-dim), no projection needed
        self.semantic_to_gnn = nn.Identity()

        # GNN 结构编码器 (接收语义特征，输出结构嵌入)
        from model.feature_aggregator import GNNStructuralEncoder

        self.gnn_encoder = GNNStructuralEncoder(
            input_dim=cfg.dual_encoder.fusion_output_dim,
            config=config,
        )

        # GNN 输出投影
        self.struct_proj = nn.Linear(
            cfg_fa.gnn_output_dim, cfg_fa.hybrid_hidden_dim // 2
        )

        # Note: Gated fusion now uses direct h_stat and h_struct without preprocessing,
        # matching the paper's Equation (7)-(8). The gate is W_g ∈ R^(2×256).

        # 门控融合
        self.gated_fusion = GatedFusionLayer(
            dim_stat=cfg_fa.hybrid_hidden_dim // 2,
            dim_struct=cfg_fa.hybrid_hidden_dim // 2,
            hidden_dim=cfg_fa.hybrid_hidden_dim,
        )

        # 统一特征投影 -> F_obj
        self.output_proj = nn.Sequential(
            nn.Linear(cfg_fa.hybrid_hidden_dim, cfg_fa.hybrid_output_dim),
            nn.LayerNorm(cfg_fa.hybrid_output_dim),
            nn.Dropout(cfg_fa.hybrid_dropout),
        )

        # 存储当前图的邻接矩阵
        self.register_buffer("adj_norm", None)
        self._has_graph = False

    def set_graph(self, adj_norm: torch.Tensor):
        """设置图结构"""
        self.adj_norm = adj_norm
        self._has_graph = True

    def forward(
        self,
        stat_features: torch.Tensor,
        semantic_features: torch.Tensor,
        node_indices: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            stat_features: (batch, stat_feature_dim) 统计特征 F_stat
            semantic_features: (batch, gnn_input_dim) 语义特征 (用于GNN输入)
            node_indices: (batch,) 节点索引 (可选，用于GNN节点选择)

        Returns:
            Dict:
                f_obj: (batch, hybrid_output_dim) 统一特征向量 F_obj
                f_stat_processed: MLP处理的统计特征
                f_struct_processed: GNN处理的结构特征
                gate_weights: 门控权重
        """
        # 1. 统计特征 -> MLP
        f_stat = self.stat_mlp(stat_features)

        # 2. 结构特征 -> GNN (如果图已设置)
        if self._has_graph and self.adj_norm is not None:
            # 投影语义特征到GNN输入维度
            gnn_input = self.semantic_to_gnn(semantic_features)
            # mini-batch: 如果输入节点数不等于全图节点数
            batch_size = gnn_input.size(0)
            full_size = self.adj_norm.size(0)
            if batch_size == full_size:
                # 全图GNN编码
                struct_embed_all = self.gnn_encoder(gnn_input, self.adj_norm)
                # 选择对应节点
                if node_indices is not None:
                    struct_embed = struct_embed_all[node_indices]
                else:
                    struct_embed = struct_embed_all
            else:
                # mini-batch: 使用本地顺序索引
                struct_embed = self.gnn_encoder(gnn_input, self.adj_norm)
            f_struct = self.struct_proj(struct_embed)
        else:
            # 无图时使用零向量
            f_struct = torch.zeros_like(f_stat)

        # 3. 门控融合
        fused, gates = self.gated_fusion(f_stat, f_struct)

        # 4. 输出投影
        f_obj = self.output_proj(fused)

        return {
            "f_obj": f_obj,
            "f_stat_processed": f_stat,
            "f_struct_processed": f_struct,
            "gate_weights": gates,
        }


# ============================================================
# 无GNN的对比模型 (消融实验用)
# ============================================================


class MLPOnlyHybrid(nn.Module):
    """仅使用 MLP，不使用 GNN (消融实验对照)"""

    def __init__(self, config=None):
        super().__init__()
        cfg_fa = config or cfg.feature_aggregator

        self.mlp = nn.Sequential(
            nn.Linear(cfg_fa.stat_feature_dim, cfg_fa.hybrid_hidden_dim),
            nn.LayerNorm(cfg_fa.hybrid_hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg_fa.hybrid_dropout),
            nn.Linear(cfg_fa.hybrid_hidden_dim, cfg_fa.hybrid_hidden_dim // 2),
            nn.LayerNorm(cfg_fa.hybrid_hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(cfg_fa.hybrid_hidden_dim // 2, cfg_fa.hybrid_output_dim),
            nn.LayerNorm(cfg_fa.hybrid_output_dim),
        )

    def set_graph(self, adj_norm):
        pass  # 无操作

    def forward(self, stat_features, semantic_features=None, node_indices=None):
        f_obj = self.mlp(stat_features)
        return {
            "f_obj": f_obj,
            "gate_weights": torch.ones(stat_features.size(0), 2) * 0.5,
        }

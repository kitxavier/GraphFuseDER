"""
图神经网络 (GNN) 模块 

基于外键、业务规则、ETL 作业日志构建异构图，
学习数据对象间的结构关系，生成结构嵌入 F_struct。
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config.config import cfg

# ============================================================
# 简化的图卷积层 (GCN Layer)
# ============================================================


class GraphConvLayer(nn.Module):
    """
    图卷积层
    实现: H' = sigma(A_hat @ H @ W)
    其中 A_hat 是归一化邻接矩阵
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.bn = nn.BatchNorm1d(out_dim)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (num_nodes, in_dim) 节点特征
            adj_norm: (num_nodes, num_nodes) 归一化邻接矩阵

        Returns:
            (num_nodes, out_dim)
        """
        # 消息传递: 如果批次大小与邻接矩阵匹配则使用图卷积
        if x.size(0) == adj_norm.size(0):
            out = torch.mm(adj_norm, x)  # (num_nodes, in_dim)
        else:
            # 不匹配时跳过消息传递 (用于mini-batch训练)
            out = x
        out = self.linear(out)
        out = self.bn(out)
        out = F.relu(out)
        out = self.dropout(out)
        return out


# ============================================================
# 异构图神经网络 (Heterogeneous GNN)
# ============================================================


class HeteroGNN(nn.Module):
    """
    异构图神经网络
    支持多种边类型: 外键关系, 业务规则关联, ETL 依赖

    """

    def __init__(self, input_dim: int = None, config=None):
        super().__init__()
        cfg_fa = config or cfg.feature_aggregator

        input_dim = input_dim or cfg_fa.gnn_input_dim
        hidden_dim = cfg_fa.gnn_hidden_dim
        output_dim = cfg_fa.gnn_output_dim
        num_layers = cfg_fa.gnn_num_layers
        dropout = cfg_fa.gnn_dropout

        # 节点类型映射 (不同类型可分配不同变换)
        self.node_type_proj = nn.Linear(input_dim, hidden_dim)

        # 多层 GCN
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(
                GraphConvLayer(
                    hidden_dim if i > 0 else hidden_dim,
                    hidden_dim if i < num_layers - 1 else output_dim,
                    dropout,
                )
            )

        # 残差连接
        self.use_residual = num_layers > 1
        if self.use_residual:
            self.residual_proj = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (num_nodes, input_dim) 初始节点特征 (来自BERT编码)
            adj_norm: (num_nodes, num_nodes) 归一化邻接矩阵

        Returns:
            (num_nodes, output_dim) 结构嵌入 F_struct
        """
        h = self.node_type_proj(x)

        for i, layer in enumerate(self.layers):
            h_new = layer(h, adj_norm)
            h = h_new

        # 残差连接
        if self.use_residual:
            h = h + self.residual_proj(x)

        return h


# ============================================================
# 图构建工具
# ============================================================


def build_normalized_adjacency(
    num_nodes: int,
    edges: List[Tuple[int, int, str]],
    add_self_loops: bool = True,
) -> torch.Tensor:
    """
    构建归一化邻接矩阵

    Args:
        num_nodes: 节点数量
        edges: [(src, dst, type), ...] 边列表
        add_self_loops: 是否添加自环

    Returns:
        adj_norm: (num_nodes, num_nodes) 对称归一化邻接矩阵
    """
    adj = torch.zeros(num_nodes, num_nodes)

    for src, dst, etype in edges:
        adj[src, dst] = 1.0

    if add_self_loops:
        adj = adj + torch.eye(num_nodes)

    # 对称归一化: D^(-1/2) @ A @ D^(-1/2)
    degrees = adj.sum(dim=1)
    deg_inv_sqrt = torch.pow(degrees, -0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    deg_inv_sqrt_mat = torch.diag(deg_inv_sqrt)

    adj_norm = deg_inv_sqrt_mat @ adj @ deg_inv_sqrt_mat

    return adj_norm


# ============================================================
# GNN 编码器（完整封装）
# ============================================================


class GNNStructuralEncoder(nn.Module):
    """
    GNN 结构编码器
    接收语义特征，通过 GNN 学习结构嵌入

    """

    def __init__(self, input_dim: int = None, config=None):
        super().__init__()
        cfg_fa = config or cfg.feature_aggregator

        input_dim = input_dim or cfg_fa.gnn_input_dim
        self.input_proj = nn.Linear(input_dim, cfg_fa.gnn_hidden_dim)

        # 主 GNN
        self.gnn = HeteroGNN(input_dim=cfg_fa.gnn_hidden_dim, config=config)

        # 边类型编码 (学习不同类型边的权重)
        self.edge_type_embedding = nn.Embedding(3, 16)  # FK, BR, ETL

    def forward(
        self, node_features: torch.Tensor, adj_norm: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            node_features: (num_nodes, input_dim) 节点语义特征
            adj_norm: (num_nodes, num_nodes) 归一化邻接矩阵

        Returns:
            (num_nodes, output_dim) 结构嵌入
        """
        # 投影到隐藏空间
        h = self.input_proj(node_features)
        # GNN 编码
        struct_embed = self.gnn(h, adj_norm)
        return struct_embed

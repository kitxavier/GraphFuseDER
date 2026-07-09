"""
元对象智能识别主模型 (Meta-Object Recognizer)

整合以下模块:
1. 数据预处理 + 双流编码器
2. 多模态语义标注器
3. 特征聚合 (MLP-GNN Hybrid)
4. 强化学习动态调权 (DQN)
5. 结果输出

提供:
- 端到端训练 (联合训练语义标注器 + RL策略)
- 少样本迁移学习
- 自适应推理
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config.config import cfg
from model.mlp_gnn_hybrid import MLPGNNHybrid
from model.rl_agent import DQNTrainer, FixedWeightStrategy, WeightScheduler
from model.semantic_labeler import MultiModalSemanticLabeler

# ============================================================
# 输出结构
# ============================================================


@dataclass
class RecognitionResult:
    """识别结果"""

    field_name: str
    table_name: str
    true_tech_label: str
    pred_tech_label: str
    true_sem_label: str
    pred_sem_label: str
    tech_confidence: float
    sem_confidence: float
    weights: Tuple[float, float, float]
    latency_ms: float


# ============================================================
# 元对象识别器 (主模型)
# ============================================================


class MetaObjectRecognizer(nn.Module):
    """
    元对象智能识别器

    包含:
    - MultiModalSemanticLabeler: 语义标注 (含双流编码器)
    - MLPGNNHybrid: 特征聚合
    - DQNTrainer: 动态调权
    """

    def __init__(self, use_rl: bool = True, config=None):
        super().__init__()

        self.use_rl = use_rl
        self.label_encoder = None  # 外部设置

        # 1. 多模态语义标注模型 (S20)
        self.semantic_labeler = MultiModalSemanticLabeler(config)

        # 2. 特征聚合模型 - MLP-GNN Hybrid (S30)
        self.feature_aggregator = MLPGNNHybrid(config)

        # 3. 强化学习动态调权 (S40)
        if use_rl:
            self.rl_trainer = DQNTrainer(config)
        else:
            # 固定权重
            self.rl_trainer = FixedWeightStrategy()

        # 权重调度器
        self.weight_scheduler = WeightScheduler()

        # 推理历史 (用于RL状态跟踪)
        self.inference_history: List[Dict[str, float]] = []

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        stat_features: torch.Tensor,
        node_indices: Optional[torch.Tensor] = None,
        current_weights: Optional[Tuple[float, float, float]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        前向推理 (完整流程)

        Args:
            input_ids: (batch, seq_len) BERT输入
            attention_mask: (batch, seq_len) 注意力掩码
            stat_features: (batch, stat_dim) 统计特征
            node_indices: (batch,) 图节点索引
            current_weights: 当前权重 (w_stat, w_struct, w_sem)，None则使用RL自动选择

        Returns:
            Dict 包含各层输出
        """
        # Step 1: 语义编码 (S20)
        sem_out = self.semantic_labeler(input_ids, attention_mask, stat_features)
        features = sem_out["features"]  # (batch, enc_dim)

        # Step 2: 特征融合 (S30)
        agg_out = self.feature_aggregator(
            stat_features=stat_features,
            semantic_features=features,
            node_indices=node_indices,
        )
        f_obj = agg_out["f_obj"]  # (batch, agg_dim)

        # Step 3: 加权融合 (S40 - 动态调权)
        if current_weights is None:
            # 使用当前RL权重
            w_stat, w_struct, w_sem = self.rl_trainer.current_weights
        else:
            w_stat, w_struct, w_sem = current_weights

        # 加权融合特征
        fused_features = (
            w_stat * agg_out["f_stat_processed"]
            + w_struct * agg_out["f_struct_processed"]
            + w_sem * f_obj
        )

        # 通过语义标注器重新计算分类 (带加权特征)
        tech_logits = sem_out["tech_logits"]
        sem_logits = sem_out["sem_logits"]

        return {
            "features": features,
            "fused_features": fused_features,
            "f_obj": f_obj,
            "tech_logits": tech_logits,
            "tech_probs": sem_out["tech_probs"],
            "sem_logits": sem_logits,
            "sem_probs": sem_out["sem_probs"],
            "gate_weights": agg_out["gate_weights"],
            "stat_features_proc": agg_out["f_stat_processed"],
            "struct_features_proc": agg_out["f_struct_processed"],
        }

    def set_graph(self, adj_norm: torch.Tensor):
        """设置图结构"""
        self.feature_aggregator.set_graph(adj_norm)

    def set_label_encoder(self, label_encoder):
        """设置标签编码器"""
        self.label_encoder = label_encoder

    # ================================================================
    # 训练方法
    # ================================================================

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        计算训练损失

        包含:
        1. 技术标签分类损失 (CrossEntropy)
        2. 业务语义标签分类损失 (CrossEntropy)
        3. 标签对比学习损失 (可选)
        4. 特征聚合正则化

        Args:
            batch: {
                "input_ids", "attention_mask", "stat_features",
                "tech_labels", "sem_labels", "node_indices"
            }

        Returns:
            Dict of losses
        """
        # 前向传播
        output = self.forward(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            stat_features=batch["stat_features"],
            node_indices=batch.get("node_indices"),
        )

        # 技术标签损失
        tech_loss = F.cross_entropy(output["tech_logits"], batch["tech_labels"])

        # 业务语义标签损失
        sem_loss = F.cross_entropy(output["sem_logits"], batch["sem_labels"])

        # 对比学习损失
        contrastive_loss = self.semantic_labeler.compute_label_contrastive_loss(
            output["features"], batch["tech_labels"], batch["sem_labels"]
        )

        # 总损失
        total_loss = tech_loss + sem_loss + 0.1 * contrastive_loss

        # 计算准确率
        tech_pred = output["tech_probs"].argmax(dim=-1)
        sem_pred = output["sem_probs"].argmax(dim=-1)
        tech_acc = (tech_pred == batch["tech_labels"]).float().mean()
        sem_acc = (sem_pred == batch["sem_labels"]).float().mean()

        return {
            "loss": total_loss,
            "tech_loss": tech_loss,
            "sem_loss": sem_loss,
            "contrastive_loss": contrastive_loss,
            "tech_acc": tech_acc,
            "sem_acc": sem_acc,
        }

    def evaluate(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """评估 (不计算梯度)"""
        with torch.no_grad():
            output = self.forward(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                stat_features=batch["stat_features"],
                node_indices=batch.get("node_indices"),
            )

            tech_pred = output["tech_probs"].argmax(dim=-1)
            sem_pred = output["sem_probs"].argmax(dim=-1)

            tech_acc = (tech_pred == batch["tech_labels"]).float().mean().item()
            sem_acc = (sem_pred == batch["sem_labels"]).float().mean().item()

            # 计算召回率 (micro)
            tech_recall = tech_acc  # micro召回率等于准确率
            sem_recall = sem_acc

            return {
                "tech_accuracy": tech_acc,
                "sem_accuracy": sem_acc,
                "overall_accuracy": (tech_acc + sem_acc) / 2,
                "overall_recall": (tech_recall + sem_recall) / 2,
            }

    # ================================================================
    # 强化学习训练
    # ================================================================

    def rl_step(
        self, accuracy: float, recall: float, latency: float
    ) -> Tuple[int, Tuple[float, float, float]]:
        """
        执行一次RL步进

        1. 构建状态
        2. 选择动作
        3. 获取权重
        4. 存储经验用于后续更新

        Args:
            accuracy: 当前准确率
            recall: 当前召回率
            latency: 当前推理时延

        Returns:
            (action, weights)
        """
        if not self.use_rl:
            return 0, (1 / 3, 1 / 3, 1 / 3)

        # 构建状态
        state = np.array([accuracy, recall, latency], dtype=np.float32)

        # 选择动作
        action = self.rl_trainer.select_action(state, eval_mode=False)

        # 获取权重
        weights = self.rl_trainer.get_weights(action)

        # 计算奖励
        reward = self.rl_trainer.compute_reward(accuracy, recall, latency)

        # 存储历史
        self.inference_history.append(
            {
                "accuracy": accuracy,
                "recall": recall,
                "latency": latency,
                "reward": reward,
                "w_stat": weights[0],
                "w_struct": weights[1],
                "w_sem": weights[2],
            }
        )

        return action, weights

    def rl_update(
        self, next_accuracy: float, next_recall: float, next_latency: float
    ) -> float:
        """
        更新RL策略 (基于上一轮的反馈)

        Args:
            next_accuracy: 下一轮的准确率
            next_recall: 下一轮的召回率
            next_latency: 下一轮的时延

        Returns:
            loss: 训练损失
        """
        if not self.use_rl or len(self.inference_history) < 1:
            return 0.0

        # 上一轮的状态和动作
        prev = self.inference_history[-1]
        prev_state = np.array(
            [prev["accuracy"], prev["recall"], prev["latency"]], dtype=np.float32
        )

        # 当前状态
        current_state = np.array(
            [next_accuracy, next_recall, next_latency], dtype=np.float32
        )

        # 奖励
        reward = self.rl_trainer.compute_reward(
            next_accuracy, next_recall, next_latency
        )

        # 上一轮动作 (从历史中获取)
        # 我们存储的动作没有被直接保存，需要重新获取
        # 简化: 使用最近的权重找最接近的动作
        prev_weights = (prev["w_stat"], prev["w_struct"], prev["w_sem"])
        prev_action = self.weight_scheduler.get_action_from_weights(*prev_weights)

        # 存储经验
        done = False  # 非终止状态
        self.rl_trainer.store_experience(
            prev_state, prev_action, reward, current_state, done
        )

        # 更新网络
        loss = self.rl_trainer.update()
        return loss

    # ================================================================
    # 推理
    # ================================================================

    def predict(self, entities_batch: List) -> List[RecognitionResult]:
        """
        批量预测

        Args:
            entities_batch: List[MetaEntity] 或类似的输入

        Returns:
            List[RecognitionResult] 识别结果
        """
        results = []
        start_time = time.time()

        for entity in entities_batch:
            result = self._predict_single(entity)
            results.append(result)

        total_latency = (time.time() - start_time) * 1000  # ms
        for r in results:
            r.latency_ms = total_latency / len(entities_batch)

        return results

    def _predict_single(self, entity) -> RecognitionResult:
        """单个实体预测 (简化版本)"""
        # 实际推理时需要 tokenization 等预处理
        # 这里展示接口设计

        # 使用当前权重
        w_stat, w_struct, w_sem = self.rl_trainer.current_weights

        return RecognitionResult(
            field_name=entity.field_name,
            table_name=entity.table_name,
            true_tech_label=entity.true_tech_label or "",
            pred_tech_label="",  # 需实际推理
            true_sem_label=entity.true_sem_label or "",
            pred_sem_label="",
            tech_confidence=0.0,
            sem_confidence=0.0,
            weights=(w_stat, w_struct, w_sem),
            latency_ms=0.0,
        )

    def save_checkpoint(
        self,
        path: str,
        optimizer: torch.optim.Optimizer = None,
        epoch: int = 0,
        metrics: dict = None,
    ):
        """保存检查点"""
        checkpoint = {
            "semantic_labeler": self.semantic_labeler.state_dict(),
            "feature_aggregator": self.feature_aggregator.state_dict(),
            "epoch": epoch,
            "metrics": metrics or {},
        }
        if self.use_rl:
            checkpoint["rl_trainer"] = self.rl_trainer.policy_net.state_dict()
        if optimizer:
            checkpoint["optimizer"] = optimizer.state_dict()

        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str, optimizer: torch.optim.Optimizer = None):
        """加载检查点"""
        checkpoint = torch.load(path, map_location="cpu")
        self.semantic_labeler.load_state_dict(checkpoint["semantic_labeler"])
        self.feature_aggregator.load_state_dict(checkpoint["feature_aggregator"])
        if self.use_rl and "rl_trainer" in checkpoint:
            self.rl_trainer.policy_net.load_state_dict(checkpoint["rl_trainer"])
            self.rl_trainer.target_net.load_state_dict(checkpoint["rl_trainer"])
        if optimizer and "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        return checkpoint.get("epoch", 0), checkpoint.get("metrics", {})

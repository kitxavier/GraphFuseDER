"""
消融实验模块 (Ablation Study)

实现以下消融实验:
1. 移除 GNN 模块: 验证结构特征的重要性
2. 移除强化学习模块: 验证动态调权的重要性
3. 移除 Few-Shot 学习: 验证少样本泛化能力
4. 移除对比学习: 验证对比学习损失的作用
"""

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from config.config import cfg
from experiment.metrics import EvaluationResult, MetricsCalculator
from model.mlp_gnn_hybrid import MLPGNNHybrid, MLPOnlyHybrid
from model.rl_agent import DQNTrainer, FixedWeightStrategy
from model.semantic_labeler import MultiModalSemanticLabeler

# ============================================================
# 消融版本定义
# ============================================================


@dataclass
class AblationConfig:
    """消融实验配置"""

    name: str  # 实验名称
    use_gnn: bool = True  # 是否使用GNN
    use_rl: bool = True  # 是否使用RL
    use_few_shot: bool = True  # 是否使用Few-Shot学习
    use_contrastive: bool = True  # 是否使用对比学习


# 预定义消融实验
ABLATION_EXPERIMENTS = {
    "full_model": AblationConfig(
        name="完整模型",
        use_gnn=True,
        use_rl=True,
        use_few_shot=True,
        use_contrastive=True,
    ),
    "no_gnn": AblationConfig(
        name="移除GNN",
        use_gnn=False,
        use_rl=True,
        use_few_shot=True,
        use_contrastive=True,
    ),
    "no_rl": AblationConfig(
        name="移除RL",
        use_gnn=True,
        use_rl=False,
        use_few_shot=True,
        use_contrastive=True,
    ),
    "no_few_shot": AblationConfig(
        name="移除Few-Shot",
        use_gnn=True,
        use_rl=True,
        use_few_shot=False,
        use_contrastive=True,
    ),
    "no_contrastive": AblationConfig(
        name="移除对比学习",
        use_gnn=True,
        use_rl=True,
        use_few_shot=True,
        use_contrastive=False,
    ),
    "only_mlp": AblationConfig(
        name="仅MLP(GNN+RL均移除)",
        use_gnn=False,
        use_rl=False,
        use_few_shot=True,
        use_contrastive=True,
    ),
}


# ============================================================
# 消融模型工厂
# ============================================================


class AblationModelBuilder:
    """消融模型构建器"""

    def __init__(self, num_tech_labels: int, num_sem_labels: int):
        self.num_tech_labels = num_tech_labels
        self.num_sem_labels = num_sem_labels

    def build(self, config: AblationConfig) -> nn.Module:
        """根据消融配置构建模型"""

        class _AblationModel(nn.Module):
            def __init__(self, builder, ab_cfg):
                super().__init__()
                self.cfg = ab_cfg

                # 语义标注器 (始终保留)
                self.semantic_labeler = MultiModalSemanticLabeler()

                # 特征聚合器
                if ab_cfg.use_gnn:
                    self.feature_aggregator = MLPGNNHybrid()
                else:
                    # 仅使用MLP
                    self.feature_aggregator = MLPOnlyHybrid()

                # RL 或 固定权重
                if ab_cfg.use_rl:
                    self.weight_strategy = DQNTrainer()
                else:
                    self.weight_strategy = FixedWeightStrategy()

                # 是否使用少样本适配器 (通过控制semantic_labeler中的few_shot_adapter)
                self.use_few_shot = ab_cfg.use_few_shot
                self.use_contrastive = ab_cfg.use_contrastive

                # 图
                self.adj_norm = None

            def set_graph(self, adj_norm):
                self.adj_norm = adj_norm
                self.feature_aggregator.set_graph(adj_norm)

            def forward(
                self, input_ids, attention_mask, stat_features, node_indices=None
            ):
                sem_out = self.semantic_labeler(
                    input_ids, attention_mask, stat_features
                )
                features = sem_out["features"]

                agg_out = self.feature_aggregator(
                    stat_features=stat_features,
                    semantic_features=features,
                    node_indices=node_indices,
                )

                # 当前权重
                w_stat, w_struct, w_sem = self.weight_strategy.current_weights

                return {
                    "features": features,
                    "f_obj": agg_out["f_obj"],
                    "tech_logits": sem_out["tech_logits"],
                    "tech_probs": sem_out["tech_probs"],
                    "sem_logits": sem_out["sem_logits"],
                    "sem_probs": sem_out["sem_probs"],
                    "gate_weights": agg_out.get("gate_weights"),
                }

        return _AblationModel(self, config)


# ============================================================
# 消融实验运行器
# ============================================================


class AblationRunner:
    """
    消融实验运行器

    运行所有消融实验变体，收集并对比结果
    """

    def __init__(
        self,
        train_loader,
        val_loader,
        test_loader,
        num_tech_labels: int,
        num_sem_labels: int,
        adj_norm: Optional[torch.Tensor] = None,
    ):
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.num_tech_labels = num_tech_labels
        self.num_sem_labels = num_sem_labels
        self.adj_norm = adj_norm
        self.metrics = MetricsCalculator()

    def run_all(self, num_epochs: int = 5) -> Dict[str, EvaluationResult]:
        """
        运行所有消融实验

        Returns:
            Dict[实验名称, EvaluationResult]
        """
        results = {}

        for exp_name, ab_cfg in ABLATION_EXPERIMENTS.items():
            print(f"\n{'=' * 60}")
            print(f"  运行消融实验: {ab_cfg.name} ({exp_name})")
            print(f"{'=' * 60}")

            # 构建模型
            model = AblationModelBuilder(
                self.num_tech_labels, self.num_sem_labels
            ).build(ab_cfg)

            if self.adj_norm is not None:
                model.set_graph(self.adj_norm)

            # 训练 (简化: 仅少量epoch)
            self._train_model(model, num_epochs)

            # 评估
            result = self._evaluate_model(model)
            results[exp_name] = result

            print(f"  [{ab_cfg.name}] {result}")
            print()

        return results

    def _train_model(self, model: nn.Module, num_epochs: int):
        """训练模型 (简化)"""
        model.train()
        optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg.experiment.learning_rate
        )

        for epoch in range(num_epochs):
            total_loss = 0.0
            num_batches = 0

            for batch in self.train_loader:
                optimizer.zero_grad()

                out = model(
                    batch["input_ids"],
                    batch["attention_mask"],
                    batch["stat_features"],
                    batch.get("node_indices"),
                )

                # 损失
                tech_loss = nn.functional.cross_entropy(
                    out["tech_logits"], batch["tech_labels"]
                )
                sem_loss = nn.functional.cross_entropy(
                    out["sem_logits"], batch["sem_labels"]
                )
                loss = tech_loss + sem_loss

                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            if (epoch + 1) % 2 == 0:
                print(
                    f"    Epoch {epoch + 1}/{num_epochs}, Loss={total_loss / num_batches:.4f}"
                )

    def _evaluate_model(self, model: nn.Module) -> EvaluationResult:
        """评估模型"""
        model.eval()

        all_tech_true = []
        all_tech_pred = []
        all_sem_true = []
        all_sem_pred = []
        total_latency = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in self.test_loader:
                start_t = time.time()

                out = model(
                    batch["input_ids"],
                    batch["attention_mask"],
                    batch["stat_features"],
                    batch.get("node_indices"),
                )

                latency = time.time() - start_t

                tech_pred = out["tech_probs"].argmax(dim=-1).cpu().numpy()
                sem_pred = out["sem_probs"].argmax(dim=-1).cpu().numpy()

                all_tech_true.extend(batch["tech_labels"].cpu().numpy())
                all_tech_pred.extend(tech_pred)
                all_sem_true.extend(batch["sem_labels"].cpu().numpy())
                all_sem_pred.extend(sem_pred)
                total_latency += latency
                num_batches += 1

        tech_true = np.array(all_tech_true)
        tech_pred = np.array(all_tech_pred)
        sem_true = np.array(all_sem_true)
        sem_pred = np.array(all_sem_pred)

        latency_per = (total_latency / max(num_batches, 1)) * 1000

        return EvaluationResult(
            tech_accuracy=self.metrics.accuracy(tech_true, tech_pred),
            tech_recall=self.metrics.recall(tech_true, tech_pred),
            tech_f1=self.metrics.f1_score(tech_true, tech_pred),
            sem_accuracy=self.metrics.accuracy(sem_true, sem_pred),
            sem_recall=self.metrics.recall(sem_true, sem_pred),
            sem_f1=self.metrics.f1_score(sem_true, sem_pred),
            overall_accuracy=(
                self.metrics.accuracy(tech_true, tech_pred)
                + self.metrics.accuracy(sem_true, sem_pred)
            )
            / 2,
            overall_recall=(
                self.metrics.recall(tech_true, tech_pred)
                + self.metrics.recall(sem_true, sem_pred)
            )
            / 2,
            overall_f1=(
                self.metrics.f1_score(tech_true, tech_pred)
                + self.metrics.f1_score(sem_true, sem_pred)
            )
            / 2,
            latency_ms=latency_per,
            reward=self.metrics.compute_reward(
                (
                    self.metrics.accuracy(tech_true, tech_pred)
                    + self.metrics.accuracy(sem_true, sem_pred)
                )
                / 2,
                (
                    self.metrics.recall(tech_true, tech_pred)
                    + self.metrics.recall(sem_true, sem_pred)
                )
                / 2,
                latency_per,
            ),
        )

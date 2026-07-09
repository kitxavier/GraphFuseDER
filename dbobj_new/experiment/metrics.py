"""
评估指标模块
计算各项指标: 准确率, 召回率, F1, 时延, 综合奖励值
"""

import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from config.config import cfg

# ============================================================
# 核心评估指标
# ============================================================


class MetricsCalculator:
    """
    评估指标计算器

    提供:
    - 准确率 (Accuracy)
    - 召回率 (Recall)
    - F1 分数
    - 计算时延 (Latency)
    - 综合奖励值 (R = alpha*Acc + beta*Recall - gamma*Latency)
    """

    @staticmethod
    def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """准确率"""
        if len(y_true) == 0:
            return 0.0
        return float(np.mean(y_true == y_pred))

    @staticmethod
    def recall(y_true: np.ndarray, y_pred: np.ndarray, average: str = "micro") -> float:
        """召回率"""
        if len(y_true) == 0:
            return 0.0

        if average == "micro":
            # Micro: 全局计算
            correct = np.sum(y_true == y_pred)
            return float(correct) / len(y_true)
        elif average == "macro":
            # Macro: 各类平均
            classes = np.unique(np.concatenate([y_true, y_pred]))
            recalls = []
            for c in classes:
                mask = y_true == c
                if np.sum(mask) > 0:
                    tp = np.sum((y_pred == c) & mask)
                    recalls.append(tp / np.sum(mask))
            return float(np.mean(recalls)) if recalls else 0.0
        else:
            return MetricsCalculator.accuracy(y_true, y_pred)

    @staticmethod
    def f1_score(
        y_true: np.ndarray, y_pred: np.ndarray, average: str = "micro"
    ) -> float:
        """F1 分数"""
        if average == "micro":
            acc = MetricsCalculator.accuracy(y_true, y_pred)
            rec = MetricsCalculator.recall(y_true, y_pred, "micro")
            if acc + rec == 0:
                return 0.0
            return 2 * acc * rec / (acc + rec)
        else:
            # Macro F1
            classes = np.unique(np.concatenate([y_true, y_pred]))
            f1_scores = []
            for c in classes:
                mask = y_true == c
                if np.sum(mask) == 0:
                    continue
                tp = np.sum((y_pred == c) & mask)
                fp = np.sum((y_pred == c) & ~mask)
                fn = np.sum((y_true == c) & (y_pred != c))

                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall_c = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                if precision + recall_c > 0:
                    f1_scores.append(2 * precision * recall_c / (precision + recall_c))
            return float(np.mean(f1_scores)) if f1_scores else 0.0

    @staticmethod
    def compute_reward(accuracy: float, recall: float, latency_ms: float) -> float:
        """
        综合奖励值
        R = alpha * Acc + beta * Recall - gamma * Latency

        Args:
            accuracy: 准确率 [0, 1]
            recall: 召回率 [0, 1]
            latency_ms: 时延 (毫秒)

        Returns:
            奖励值
        """
        alpha = cfg.rl.reward_alpha
        beta = cfg.rl.reward_beta
        gamma = cfg.rl.reward_gamma

        # 时延转换为秒
        latency_sec = latency_ms / 1000.0

        reward = alpha * accuracy + beta * recall - gamma * latency_sec
        return reward

    @staticmethod
    def latency_ms(start_time: float, end_time: float, num_samples: int) -> float:
        """计算平均时延 (毫秒/样本)"""
        if num_samples == 0:
            return 0.0
        return (end_time - start_time) * 1000.0 / num_samples


# ============================================================
# 完整评估结果
# ============================================================


@dataclass
class EvaluationResult:
    """完整评估结果"""

    # 技术标签
    tech_accuracy: float = 0.0
    tech_recall: float = 0.0
    tech_f1: float = 0.0

    # 业务语义标签
    sem_accuracy: float = 0.0
    sem_recall: float = 0.0
    sem_f1: float = 0.0

    # 综合
    overall_accuracy: float = 0.0
    overall_recall: float = 0.0
    overall_f1: float = 0.0

    # 性能
    latency_ms: float = 0.0

    # 奖励
    reward: float = 0.0

    # 权重 (如果适用)
    weights: Tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)

    def to_dict(self) -> Dict[str, float]:
        """转换为字典"""
        return {
            "tech_accuracy": self.tech_accuracy,
            "tech_recall": self.tech_recall,
            "tech_f1": self.tech_f1,
            "sem_accuracy": self.sem_accuracy,
            "sem_recall": self.sem_recall,
            "sem_f1": self.sem_f1,
            "overall_accuracy": self.overall_accuracy,
            "overall_recall": self.overall_recall,
            "overall_f1": self.overall_f1,
            "latency_ms": self.latency_ms,
            "reward": self.reward,
            "w_stat": self.weights[0],
            "w_struct": self.weights[1],
            "w_sem": self.weights[2],
        }

    def __str__(self) -> str:
        return (
            f"Tech:  Acc={self.tech_accuracy:.4f}  Rec={self.tech_recall:.4f}  "
            f"F1={self.tech_f1:.4f}  |  "
            f"Sem:   Acc={self.sem_accuracy:.4f}  Rec={self.sem_recall:.4f}  "
            f"F1={self.sem_f1:.4f}  |  "
            f"Overall:  Acc={self.overall_accuracy:.4f}  Rec={self.overall_recall:.4f}  "
            f"F1={self.overall_f1:.4f}  |  "
            f"Latency={self.latency_ms:.2f}ms  Reward={self.reward:.4f}"
        )

"""
实验主运行器

整合所有实验:
1. 数据集生成
2. 模型训练 (含RL训练)
3. 对比实验
4. 消融实验
5. 结果汇总和可视化
"""

import json
import os
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from config.config import cfg
from experiment.ablation import ABLATION_EXPERIMENTS, AblationRunner
from experiment.baselines import (
    BertOnlyRecognizer,
    FixedWeightRecognizer,
    RuleBasedRecognizer,
)
from experiment.dataset import ExperimentDataset
from experiment.metrics import EvaluationResult, MetricsCalculator
from model.meta_object_recognizer import MetaObjectRecognizer

# ============================================================
# 实验运行器
# ============================================================


class ExperimentRunner:
    """
    实验主运行器

    管理整个实验流程:
    1. 初始化数据集
    2. 运行基线方法
    3. 训练本文模型
    4. 运行消融实验
    5. 收集结果
    6. 生成报告
    """

    def __init__(self, scenario: str = "all", seed: int = 42):
        self.scenario = scenario
        self.seed = seed
        self.dataset = ExperimentDataset(scenario, seed)
        self.metrics = MetricsCalculator()
        self.results: Dict[str, EvaluationResult] = {}
        self.detailed_results: Dict[str, Any] = {}

        # 创建输出目录
        os.makedirs(cfg.results_dir, exist_ok=True)
        os.makedirs(cfg.figures_dir, exist_ok=True)

        print(f"数据集信息:")
        print(f"  实体总数: {self.dataset.num_nodes}")
        print(f"  训练集: {len(self.dataset.train_entities)}")
        print(f"  验证集: {len(self.dataset.val_entities)}")
        print(f"  测试集: {len(self.dataset.test_entities)}")
        print(f"  少样本集: {len(self.dataset.few_shot_entities)}")
        print(f"  技术标签数: {self.dataset.num_tech_labels}")
        print(f"  业务语义标签数: {self.dataset.num_sem_labels}")

    # ============================================================
    # 1. 运行基线方法
    # ============================================================

    def run_baselines(self) -> Dict[str, EvaluationResult]:
        """运行所有基线方法"""
        print("\n" + "=" * 60)
        print("  运行基线实验 (Baselines)")
        print("=" * 60)

        baseline_results = {}

        # 1.1 规则匹配法
        print("\n[1/3] 规则匹配法 (Rule-based)...")
        rule_recognizer = RuleBasedRecognizer()
        rule_result = rule_recognizer.evaluate(self.dataset.test_entities)
        baseline_results["rule_based"] = rule_result
        print(f"  -> {rule_result}")

        # 1.2 单一模型法 (仅BERT)
        print("\n[2/3] 单一模型法 (BERT-Only)...")
        train_loader, val_loader, test_loader = self.dataset.get_dataloaders()
        bert_model = BertOnlyRecognizer(
            self.dataset.num_tech_labels, self.dataset.num_sem_labels
        )
        self._train_epochs(
            bert_model, train_loader, num_epochs=10, model_name="BERT-Only"
        )
        bert_result = bert_model.evaluate(test_loader)
        baseline_results["bert_only"] = bert_result
        print(f"  -> {bert_result}")

        # 1.3 固定权重法
        print("\n[3/3] 固定权重法 (Fixed-Weight)...")
        fixed_model = FixedWeightRecognizer(
            self.dataset.num_tech_labels, self.dataset.num_sem_labels
        )
        fixed_model.set_graph(self.dataset.adj_norm)
        self._train_epochs(
            fixed_model, train_loader, num_epochs=10, model_name="Fixed-Weight"
        )
        fixed_result = fixed_model.evaluate(test_loader)
        baseline_results["fixed_weight"] = fixed_result
        print(f"  -> {fixed_result}")

        self.results.update(baseline_results)
        return baseline_results

    # ============================================================
    # 2. 训练本文完整模型
    # ============================================================

    def train_patent_model(self, num_epochs: int = 20) -> EvaluationResult:
        """
        训练本文完整模型 (含RL动态调权)

        Returns:
            测试集评估结果
        """
        print("\n" + "=" * 60)
        print("  训练本文完整模型 (Meta-Object Recognizer)")
        print("=" * 60)

        train_loader, val_loader, test_loader = self.dataset.get_dataloaders()

        # 构建模型
        model = MetaObjectRecognizer(use_rl=True)
        model.set_graph(self.dataset.adj_norm)

        # 优化器
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg.experiment.learning_rate,
            weight_decay=cfg.experiment.weight_decay,
        )

        # 训练循环
        best_val_acc = 0.0
        patience_counter = 0
        train_losses = []
        val_accs = []

        for epoch in range(num_epochs):
            # 训练阶段
            model.train()
            epoch_loss = 0.0
            num_batches = 0

            for batch in train_loader:
                optimizer.zero_grad()

                # 前向传播
                losses = model.compute_loss(batch)
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                epoch_loss += losses["loss"].item()
                num_batches += 1

                # RL步进 (每批处理完后更新)
                if model.use_rl and num_batches % 5 == 0:
                    # 使用当前批次的指标进行RL更新
                    model.rl_update(
                        losses["tech_acc"].item(),
                        losses["sem_acc"].item(),
                        0.1,  # 模拟时延
                    )

            avg_loss = epoch_loss / max(num_batches, 1)
            train_losses.append(avg_loss)

            # 验证阶段
            if (epoch + 1) % cfg.experiment.eval_interval == 0:
                val_result = self._evaluate_model(model, val_loader)
                val_acc = val_result.overall_accuracy
                val_accs.append(val_acc)

                print(
                    f"  Epoch {epoch + 1}/{num_epochs}, Loss={avg_loss:.4f}, "
                    f"Val Acc={val_acc:.4f}, "
                    f"Weights=({model.rl_trainer.current_weights[0]:.2f}, "
                    f"{model.rl_trainer.current_weights[1]:.2f}, "
                    f"{model.rl_trainer.current_weights[2]:.2f})"
                )

                # 早停
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    patience_counter = 0
                    # 保存最佳模型
                    model.save_checkpoint(
                        os.path.join(cfg.model_dir, "best_model.pt"), optimizer, epoch
                    )
                else:
                    patience_counter += 1
                    if patience_counter >= cfg.experiment.early_stop_patience:
                        print(f"  早停于 epoch {epoch + 1}")
                        break

        # 加载最佳模型并测试
        model.load_checkpoint(os.path.join(cfg.model_dir, "best_model.pt"))

        # 测试评估
        test_result = self._evaluate_model(model, test_loader)
        self.results["patent_model"] = test_result

        print(f"\n  测试集结果: {test_result}")

        # 保存详细训练历史
        self.detailed_results["patent_model"] = {
            "train_losses": train_losses,
            "val_accs": val_accs,
            "final_weights": list(model.rl_trainer.current_weights),
            "rl_history": model.inference_history,
        }

        return test_result

    # ============================================================
    # 3. 运行消融实验
    # ============================================================

    def run_ablation(self, num_epochs: int = 5) -> Dict[str, EvaluationResult]:
        """运行消融实验"""
        print("\n" + "=" * 60)
        print("  运行消融实验 (Ablation Study)")
        print("=" * 60)

        train_loader, val_loader, test_loader = self.dataset.get_dataloaders()

        runner = AblationRunner(
            train_loader,
            val_loader,
            test_loader,
            self.dataset.num_tech_labels,
            self.dataset.num_sem_labels,
            self.dataset.adj_norm,
        )

        ablation_results = runner.run_all(num_epochs=num_epochs)
        self.results.update({f"ablation_{k}": v for k, v in ablation_results.items()})

        return ablation_results

    # ============================================================
    # 4. 汇总结果并生成报告
    # ============================================================

    def generate_report(self) -> pd.DataFrame:
        """生成实验结果汇总报告"""
        print("\n" + "=" * 60)
        print("  实验结果汇总")
        print("=" * 60)

        rows = []
        for name, result in self.results.items():
            row = result.to_dict()
            row["method"] = name
            rows.append(row)

        df = pd.DataFrame(rows)

        # 排序列
        cols = [
            "method",
            "overall_accuracy",
            "overall_recall",
            "overall_f1",
            "tech_accuracy",
            "sem_accuracy",
            "latency_ms",
            "reward",
            "w_stat",
            "w_struct",
            "w_sem",
        ]
        available_cols = [c for c in cols if c in df.columns]
        df = df[available_cols]

        # 按 overall_accuracy 降序排列
        df = df.sort_values("overall_accuracy", ascending=False).reset_index(drop=True)

        # 保存CSV
        csv_path = os.path.join(cfg.results_dir, "experiment_results.csv")
        df.to_csv(csv_path, index=False)
        print(f"\n结果已保存至: {csv_path}")

        # 打印表格
        print("\n" + df.to_string(index=False))
        print()

        return df

    def print_summary(self):
        """打印实验摘要"""
        print("\n" + "=" * 70)
        print("  实验总结 (Experiment Summary)")
        print("=" * 70)
        print(f"""
  数据集: {self.scenario}
  实体总数: {self.dataset.num_nodes}
  训练/验证/测试: {len(self.dataset.train_entities)}/{len(self.dataset.val_entities)}/{len(self.dataset.test_entities)}

  对比实验:
  {"规则匹配法":<20} {self.results.get("rule_based", EvaluationResult())}
  {"单一模型法 (BERT)":<20} {self.results.get("bert_only", EvaluationResult())}
  {"固定权重法":<20} {self.results.get("fixed_weight", EvaluationResult())}

  本文方法:
  {"本文完整模型":<20} {self.results.get("patent_model", EvaluationResult())}

  消融实验:
""")
        for key, result in self.results.items():
            if key.startswith("ablation_"):
                name = ABLATION_EXPERIMENTS.get(
                    key.replace("ablation_", ""), type("", (), {"name": key})()
                ).name
                print(f"  {name:<20} {result}")

    # ============================================================
    # 辅助方法
    # ============================================================

    def _train_epochs(
        self,
        model: torch.nn.Module,
        loader,
        num_epochs: int = 10,
        model_name: str = "Model",
    ):
        """训练模型若干epoch"""
        model.train()
        optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg.experiment.learning_rate
        )

        for epoch in range(num_epochs):
            total_loss = 0.0
            num_batches = 0

            for batch in loader:
                optimizer.zero_grad()

                out = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    stat_features=batch.get("stat_features"),
                    node_indices=batch.get("node_indices"),
                )

                tech_loss = torch.nn.functional.cross_entropy(
                    out["tech_logits"], batch["tech_labels"]
                )
                sem_loss = torch.nn.functional.cross_entropy(
                    out["sem_logits"], batch["sem_labels"]
                )
                loss = tech_loss + sem_loss
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            if (epoch + 1) % 5 == 0:
                print(
                    f"    [{model_name}] Epoch {epoch + 1}/{num_epochs}, "
                    f"Loss={total_loss / max(num_batches, 1):.4f}"
                )

    def _evaluate_model(self, model: torch.nn.Module, loader) -> EvaluationResult:
        """评估模型"""
        model.eval()

        all_tech_true = []
        all_tech_pred = []
        all_sem_true = []
        all_sem_pred = []
        total_latency = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in loader:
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

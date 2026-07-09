#!/usr/bin/env python3
"""
基于真实数据集的元对象智能识别实验

使用 Chinook + Northwind 真实数据库的元数据，
执行完整的对比实验 + 模型 + 消融实验
"""

import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

# 添加项目根目录到路径
_script_dir = os.path.dirname(os.path.abspath(__file__))
_proj_root = os.path.dirname(_script_dir)
sys.path.insert(0, _proj_root)
sys.path.insert(0, _script_dir)

from config.config import cfg
from data.preprocessing import (
    FieldMeta,
    LabelEncoder,
    MetaEntity,
    TextPreprocessor,
    compute_stat_features,
)
from data.real_dataset_importer import RealDatasetImporter
from data.synthetic_dataset import (
    MetaEntityDataset,
    get_few_shot_subset,
    split_dataset,
)
from experiment.ablation import ABLATION_EXPERIMENTS, AblationRunner
from experiment.baselines import (
    BertOnlyRecognizer,
    FixedWeightRecognizer,
    RuleBasedRecognizer,
)
from experiment.metrics import EvaluationResult, MetricsCalculator
from model.feature_aggregator import build_normalized_adjacency
from model.meta_object_recognizer import MetaObjectRecognizer


class RealDataExperiment:
    """
    真实数据集实验

    流程:
    1. 导入真实数据集 (Chinook + Northwind)
    2. 特征提取 (统计特征、文本特征、图结构)
    3. 训练/验证/测试分割
    4. 基线对比实验
    5. 模型训练 (含RL)
    6. 消融实验
    7. 结果汇总
    """

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.metrics = MetricsCalculator()
        self.label_encoder = LabelEncoder()
        self.text_preprocessor = TextPreprocessor(cfg.dual_encoder.bert_max_length)
        self.results: Dict[str, EvaluationResult] = {}

        # 1. 导入真实数据
        print("=" * 70)
        print("  导入真实数据集")
        print("=" * 70)
        importer = RealDatasetImporter(seed=seed)
        self.raw_data = importer.import_all()
        self._post_process_labels()

        # 2. 展平实体
        self.all_entities = []
        for source, entities in self.raw_data.items():
            for ent in entities:
                ent.source = source
                self.all_entities.append(ent)

        print(f"\n共导入 {sum(len(v) for v in self.raw_data.values())} 个字段")
        for src, ents in self.raw_data.items():
            tables = set(e.table_name for e in ents)
            print(f"  {src}: {len(ents)} 字段, {len(tables)} 表")

        # 3. 计算统计特征
        self.stat_feat_dict = compute_stat_features(self.all_entities)

        # 4. 构建图结构
        self.adj_norm = self._build_graph()

        # 5. 数据分割
        self.train_entities, self.val_entities, self.test_entities = split_dataset(
            self.all_entities, seed=seed
        )

        # 6. 少样本子集
        self.few_shot_entities = get_few_shot_subset(
            self.train_entities, cfg.data.few_shot_samples, seed
        )

        print(f"\n数据集分割:")
        print(
            f"  训练: {len(self.train_entities)}  验证: {len(self.val_entities)}  测试: {len(self.test_entities)}"
        )
        print(f"  少样本: {len(self.few_shot_entities)}")

        # 标签分布
        tech_labels_used = set()
        sem_labels_used = set()
        for e in self.all_entities:
            tech_labels_used.add(e.true_tech_label)
            sem_labels_used.add(e.true_sem_label)
        print(
            f"  技术标签类别: {len(tech_labels_used)}  语义标签类别: {len(sem_labels_used)}"
        )

    def _post_process_labels(self):
        """确保标签在合法的标签列表中"""
        valid_tech = set(self.label_encoder.tech_labels)
        valid_sem = set(self.label_encoder.sem_labels)

        for entities in self.raw_data.values():
            for ent in entities:
                if ent.true_tech_label not in valid_tech:
                    # 映射到最近的有效技术标签
                    for vt in [
                        "STRING",
                        "INTEGER",
                        "FLOAT",
                        "DATE",
                        "TIMESTAMP",
                        "BOOLEAN",
                        "BIGINT",
                        "DECIMAL",
                    ]:
                        if vt in ent.true_tech_label.upper():
                            ent.true_tech_label = vt
                            break
                    else:
                        ent.true_tech_label = "STRING"
                if ent.true_sem_label not in valid_sem:
                    # 尝试映射通用标签到合法标签
                    sem_fallback = {
                        "编号": "客户编号",
                        "名称": "产品名称",
                        "描述": "其他",
                        "日期": "订单日期",
                        "时间": "交易时间",
                        "城市": "其他",
                        "金额": "交易金额",
                        "数量": "库存数量",
                        "单价": "产品单价",
                        "薪资": "其他",
                    }
                    ent.true_sem_label = sem_fallback.get(ent.true_sem_label, "其他")

    def _build_graph(self) -> torch.Tensor:
        """构建图邻接矩阵"""
        num_nodes = len(self.all_entities)
        adj = torch.zeros(num_nodes, num_nodes)

        # 基于表内字段共现关系构建边
        table_fields = {}
        for i, ent in enumerate(self.all_entities):
            key = f"{getattr(ent, 'source', '')}/{ent.table_name}"
            if key not in table_fields:
                table_fields[key] = []
            table_fields[key].append(i)

        # 同一张表的字段之间建立边
        for key, indices in table_fields.items():
            for i in indices:
                for j in indices:
                    if i != j:
                        adj[i, j] = 1.0

        # 添加自环
        adj = adj + torch.eye(num_nodes)

        # 对称归一化
        degrees = adj.sum(dim=1)
        deg_inv_sqrt = torch.pow(degrees, -0.5)
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
        adj_norm = torch.diag(deg_inv_sqrt) @ adj @ torch.diag(deg_inv_sqrt)

        return adj_norm

    def _create_loader(self, entities, batch_size, shuffle):
        """创建 DataLoader"""
        dataset_obj = MetaEntityDataset(entities)

        def collate_fn(batch):
            input_ids_list = []
            attention_mask_list = []
            tech_labels_list = []
            sem_labels_list = []
            stat_features_list = []
            node_indices_list = []

            for item in batch:
                idx = item["index"]
                ent = self.all_entities[idx]
                text = ent.text_input
                tokenized = self.text_preprocessor.tokenize(text)
                input_ids_list.append(tokenized["input_ids"])
                attention_mask_list.append(tokenized["attention_mask"])

                tech_labels_list.append(item["tech_label"])
                sem_labels_list.append(item["sem_label"])

                if ent.field_meta.field_name in self.stat_feat_dict:
                    stat_feat = self.stat_feat_dict[ent.field_meta.field_name]
                else:
                    stat_feat = np.zeros(cfg.feature_aggregator.stat_feature_dim)
                stat_features_list.append(stat_feat)
                node_indices_list.append(idx)

            input_ids = torch.cat(input_ids_list, dim=0)
            attention_mask = torch.cat(attention_mask_list, dim=0)
            tech_labels = torch.LongTensor(tech_labels_list)
            sem_labels = torch.LongTensor(sem_labels_list)
            stat_features = torch.FloatTensor(np.array(stat_features_list))
            node_indices = torch.LongTensor(node_indices_list)

            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "tech_labels": tech_labels,
                "sem_labels": sem_labels,
                "stat_features": stat_features,
                "node_indices": node_indices,
            }

        return torch.utils.data.DataLoader(
            dataset_obj,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate_fn,
            num_workers=0,
        )

    # ================================================================
    # 实验1: 基线对比
    # ================================================================
    def run_baselines(self):
        print("\n" + "#" * 70)
        print("#  实验一: 对比实验 (Baselines) - 真实数据集")
        print("#" * 70)

        # 1.1 规则匹配法
        print("\n[1/3] 规则匹配法...")
        rule_recognizer = RuleBasedRecognizer()
        rule_result = rule_recognizer.evaluate(self.test_entities)
        self.results["rule_based"] = rule_result
        print(f"  -> {rule_result}")

        # 1.2 仅 BERT
        print("\n[2/3] 单一模型法 (BERT-Only)...")
        train_loader = self._create_loader(self.train_entities, 16, True)
        test_loader = self._create_loader(self.test_entities, 16, False)

        bert_model = BertOnlyRecognizer(
            len(self.label_encoder.tech_labels), len(self.label_encoder.sem_labels)
        )
        self._train_model(bert_model, train_loader, 10, "BERT-Only")
        bert_result = bert_model.evaluate(test_loader)
        self.results["bert_only"] = bert_result
        print(f"  -> {bert_result}")

        # 1.3 固定权重法
        print("\n[3/3] 固定权重法 (Fixed-Weight)...")
        fixed_model = FixedWeightRecognizer(
            len(self.label_encoder.tech_labels), len(self.label_encoder.sem_labels)
        )
        fixed_model.set_graph(self.adj_norm)
        self._train_model(fixed_model, train_loader, 10, "Fixed-Weight")
        fixed_result = fixed_model.evaluate(test_loader)
        self.results["fixed_weight"] = fixed_result
        print(f"  -> {fixed_result}")

        return self.results

    # ================================================================
    # 实验2: 本文模型
    # ================================================================
    def train_patent_model(self, num_epochs: int = 20):
        print("\n" + "#" * 70)
        print("#  实验二: 本文模型训练与评估 - 真实数据集")
        print("#" * 70)

        train_loader = self._create_loader(self.train_entities, 16, True)
        val_loader = self._create_loader(self.val_entities, 16, False)
        test_loader = self._create_loader(self.test_entities, 16, False)

        model = MetaObjectRecognizer(use_rl=True)
        model.set_graph(self.adj_norm)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg.experiment.learning_rate,
            weight_decay=cfg.experiment.weight_decay,
        )

        best_val_acc = 0.0
        for epoch in range(num_epochs):
            model.train()
            epoch_loss = 0.0
            num_batches = 0

            for batch in train_loader:
                optimizer.zero_grad()
                losses = model.compute_loss(batch)
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += losses["loss"].item()
                num_batches += 1

                if model.use_rl and num_batches % 5 == 0:
                    model.rl_update(
                        losses["tech_acc"].item(), losses["sem_acc"].item(), 0.1
                    )

            avg_loss = epoch_loss / max(num_batches, 1)

            if (epoch + 1) % 5 == 0 or epoch == 0:
                val_result = self._evaluate_model(model, val_loader)
                w = model.rl_trainer.current_weights
                print(
                    f"  Epoch {epoch + 1}/{num_epochs}  Loss={avg_loss:.4f}  "
                    f"Val Acc={val_result.overall_accuracy:.4f}  "
                    f"Weights=({w[0]:.2f},{w[1]:.2f},{w[2]:.2f})"
                )

                if val_result.overall_accuracy > best_val_acc:
                    best_val_acc = val_result.overall_accuracy
                    torch.save(model.state_dict(), "/tmp/best_real_model.pt")

        # 加载最佳模型
        model.load_state_dict(torch.load("/tmp/best_real_model.pt", map_location="cpu"))
        test_result = self._evaluate_model(model, test_loader)
        self.results["patent_model"] = test_result
        print(f"\n  测试集结果: {test_result}")
        return test_result

    # ================================================================
    # 实验3: 消融实验
    # ================================================================
    def run_ablation(self, num_epochs: int = 5):
        print("\n" + "#" * 70)
        print("#  实验三: 消融实验 (Ablation Study) - 真实数据集")
        print("#" * 70)

        train_loader = self._create_loader(self.train_entities, 16, True)
        val_loader = self._create_loader(self.val_entities, 16, False)
        test_loader = self._create_loader(self.test_entities, 16, False)

        runner = AblationRunner(
            train_loader,
            val_loader,
            test_loader,
            len(self.label_encoder.tech_labels),
            len(self.label_encoder.sem_labels),
            self.adj_norm,
        )
        ablation_results = runner.run_all(num_epochs=num_epochs)
        for k, v in ablation_results.items():
            self.results[f"ablation_{k}"] = v
        return ablation_results

    # ================================================================
    # 结果汇总
    # ================================================================
    def generate_report(self):
        print("\n" + "#" * 70)
        print("#  结果汇总 - 真实数据集")
        print("#" * 70)

        import pandas as pd

        rows = []
        for name, result in self.results.items():
            row = result.to_dict()
            row["method"] = name
            rows.append(row)

        df = pd.DataFrame(rows)
        cols = [
            "method",
            "overall_accuracy",
            "overall_recall",
            "overall_f1",
            "tech_accuracy",
            "sem_accuracy",
            "latency_ms",
            "reward",
        ]
        available_cols = [c for c in cols if c in df.columns]
        df = df[available_cols]
        df = df.sort_values("overall_accuracy", ascending=False).reset_index(drop=True)

        csv_path = "/home/cc/Desktop/dbobj/output/results/real_data_results.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n结果已保存: {csv_path}")
        print(f"\n{df.to_string(index=False)}")
        return df

    # ================================================================
    # 辅助方法
    # ================================================================
    def _train_model(self, model, loader, num_epochs, name=""):
        model.train()
        optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg.experiment.learning_rate
        )
        for epoch in range(num_epochs):
            total_loss = 0.0
            nb = 0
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
                nb += 1
            if (epoch + 1) % 5 == 0:
                print(
                    f"    [{name}] Epoch {epoch + 1}/{num_epochs}  Loss={total_loss / max(nb, 1):.4f}"
                )

    def _evaluate_model(self, model, loader):
        model.eval()
        all_t_t, all_t_p, all_s_t, all_s_p = [], [], [], []
        total_lat, nb = 0.0, 0
        with torch.no_grad():
            for batch in loader:
                st = time.time()
                out = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    stat_features=batch.get("stat_features"),
                    node_indices=batch.get("node_indices"),
                )
                total_lat += time.time() - st
                all_t_t.extend(batch["tech_labels"].cpu().numpy())
                all_t_p.extend(out["tech_probs"].argmax(dim=-1).cpu().numpy())
                all_s_t.extend(batch["sem_labels"].cpu().numpy())
                all_s_p.extend(out["sem_probs"].argmax(dim=-1).cpu().numpy())
                nb += 1
        t_t, t_p = np.array(all_t_t), np.array(all_t_p)
        s_t, s_p = np.array(all_s_t), np.array(all_s_p)
        lat = (total_lat / max(nb, 1)) * 1000
        return EvaluationResult(
            tech_accuracy=self.metrics.accuracy(t_t, t_p),
            tech_recall=self.metrics.recall(t_t, t_p),
            tech_f1=self.metrics.f1_score(t_t, t_p),
            sem_accuracy=self.metrics.accuracy(s_t, s_p),
            sem_recall=self.metrics.recall(s_t, s_p),
            sem_f1=self.metrics.f1_score(s_t, s_p),
            overall_accuracy=(
                self.metrics.accuracy(t_t, t_p) + self.metrics.accuracy(s_t, s_p)
            )
            / 2,
            overall_recall=(
                self.metrics.recall(t_t, t_p) + self.metrics.recall(s_t, s_p)
            )
            / 2,
            overall_f1=(
                self.metrics.f1_score(t_t, t_p) + self.metrics.f1_score(s_t, s_p)
            )
            / 2,
            latency_ms=lat,
            reward=self.metrics.compute_reward(
                (self.metrics.accuracy(t_t, t_p) + self.metrics.accuracy(s_t, s_p)) / 2,
                (self.metrics.recall(t_t, t_p) + self.metrics.recall(s_t, s_p)) / 2,
                lat,
            ),
        )


# ================================================================
# 主入口
# ================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("  基于真实数据集的元对象智能识别实验")
    print("  数据来源: Chinook + Northwind")
    print("=" * 70)

    exp = RealDataExperiment(seed=42)

    # 实验1: 基线对比
    exp.run_baselines()

    # 实验2: 本文模型
    exp.train_patent_model(num_epochs=15)

    # 实验3: 消融实验
    exp.run_ablation(num_epochs=5)

    # 结果汇总
    df = exp.generate_report()

    print("\n" + "=" * 70)
    print("  实验完成!")
    print("=" * 70)

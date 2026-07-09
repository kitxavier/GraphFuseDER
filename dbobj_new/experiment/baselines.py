"""
基线方法 (Baselines) —— 用于对比实验

实现以下基线方法:
1. 规则匹配法: 基于关键词和正则表达式
2. 单一模型法: 仅使用 BERT 或 TabNet
3. 固定权重法: 使用 MLP-GNN Hybrid 但权重固定 (不使用RL)
"""

import re
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from config.config import cfg
from data.preprocessing import LabelEncoder, TextPreprocessor
from experiment.metrics import EvaluationResult, MetricsCalculator

# ============================================================
# 1. 规则匹配法 (Rule-based)
# ============================================================


class RuleBasedRecognizer:
    """
    基于关键词和正则表达式的规则匹配法
    作为最基础的对比基线
    """

    def __init__(self):
        self.label_encoder = LabelEncoder()
        self.text_preprocessor = TextPreprocessor()

        # 技术标签规则
        self.tech_rules = {
            "INTEGER": [
                r"(?i)^(id|no|num|count|qty|quantity|seq)\b",
                r"(?i)\b(int|integer|tinyint|smallint)\b",
            ],
            "BIGINT": [r"(?i)\b(bigint|long)\b"],
            "FLOAT": [
                r"(?i)\b(price|amount|balance|rate|total|fee|cost|money|salary)\b",
                r"(?i)\b(decimal|float|double|numeric|real)\b",
            ],
            "DATE": [r"(?i)\b(date|day|birth)\b"],
            "TIMESTAMP": [
                r"(?i)\b(time|timestamp|datetime|created|updated|modified)\b"
            ],
            "BOOLEAN": [r"(?i)\b(is_|has_|flag|active|enabled|status)\b"],
            "STRING": [
                r"(?i)\b(name|desc|address|email|phone|code|type|remark|comment)\b",
                r"(?i)\b(varchar|char|text)\b",
            ],
        }

        # 业务语义标签规则
        self.sem_rules = {
            "客户姓名": [
                r"(?i)^(cust_name|customer_name|user_name|emp_name|patient_name)\b",
                r"(?i)姓名$",
            ],
            "客户编号": [
                r"(?i)^(cust_id|customer_id|user_id|patient_id|emp_id)\b",
                r"(?i)(编号|id|code)$",
            ],
            "联系电话": [r"(?i)(phone|tel|mobile|contact_phone|shipping_phone)\b"],
            "邮箱地址": [r"(?i)(email|mail)\b"],
            "客户地址": [r"(?i)(address|addr|shipping_addr|location)\b"],
            "订单编号": [r"(?i)^(order_id|ord_id|detail_id)\b"],
            "订单日期": [
                r"(?i)(order_date|ord_date|open_date|cooperation_date|diag_date)\b"
            ],
            "订单金额": [r"(?i)(total_amount|total|balance|sum)\b"],
            "订单状态": [r"(?i)(order_status|status|loan_status)\b"],
            "产品名称": [r"(?i)(prod_name|product_name|drug_name)\b"],
            "产品编号": [r"(?i)(prod_id|product_id|diagnosis_code)\b"],
            "产品分类": [r"(?i)(category|prod_category)\b"],
            "产品单价": [r"(?i)(unit_price|price)\b"],
            "库存数量": [r"(?i)(stock|qty|quantity)\b"],
            "交易金额": [r"(?i)(txn_amount|amount|subtotal|total_cost)\b"],
            "交易时间": [r"(?i)(txn_time|trans_time|create_time)\b"],
            "交易流水号": [r"(?i)(txn_id|trans_id|trade_no|diag_id)\b"],
            "身份证号": [r"(?i)(id_card|id_card_no|identity)\b"],
            "性别": [r"(?i)(gender|sex)\b"],
            "出生日期": [r"(?i)(birth|birth_date|birthday|dob)\b"],
            "部门名称": [r"(?i)(dept|department)\b"],
            "岗位名称": [r"(?i)(position|job_title|role)\b"],
            "员工编号": [r"(?i)(emp_id|staff_id|doctor_id|nurse_id)\b"],
            "入职日期": [r"(?i)(hire_date|entry_date|start_work)\b"],
            "合同编号": [r"(?i)(contract_no|loan_id|pres_id|agree_id)\b"],
            "合同金额": [r"(?i)(loan_amount|contract_amount)\b"],
            "合同日期": [r"(?i)(start_date|pres_date|sign_date|contract_date)\b"],
            "合同状态": [r"(?i)(contract_status|loan_status)\b"],
            "供应商名称": [r"(?i)(supplier_name|counterparty|vendor_name)\b"],
            "供应商编号": [r"(?i)(supplier_id|vendor_id)\b"],
            "操作类型": [r"(?i)(txn_type|op_type|action_type|operation)\b"],
            "IP地址": [r"(?i)(ip_addr|ip_address|client_ip)\b"],
        }

    def predict_tech_label(self, field_name: str, raw_type: str) -> Tuple[str, float]:
        """
        基于规则预测技术标签

        Args:
            field_name: 字段名
            raw_type: 原始数据类型

        Returns:
            (预测标签, 置信度)
        """
        # 优先根据字段名判断
        for label, patterns in self.tech_rules.items():
            for pattern in patterns:
                if re.search(pattern, field_name):
                    return label, 0.7

        # 其次根据原始类型
        raw_upper = raw_type.upper()
        for label, patterns in self.tech_rules.items():
            for pattern in patterns:
                if re.search(pattern, raw_upper):
                    return label, 0.5

        return "STRING", 0.3

    def predict_sem_label(self, field_name: str) -> Tuple[str, float]:
        """
        基于规则预测业务语义标签

        Args:
            field_name: 字段名

        Returns:
            (预测标签, 置信度)
        """
        for label, patterns in self.sem_rules.items():
            for pattern in patterns:
                if re.search(pattern, field_name):
                    return label, 0.7

        return "其他", 0.3

    def evaluate(self, entities: List) -> EvaluationResult:
        """
        评估规则方法性能

        Args:
            entities: List[MetaEntity]

        Returns:
            EvaluationResult
        """
        tech_true = []
        tech_pred = []
        sem_true = []
        sem_pred = []

        start_time = time.time()

        for ent in entities:
            # 预测
            tech_lbl, _ = self.predict_tech_label(ent.field_name, ent.raw_type)
            sem_lbl, _ = self.predict_sem_label(ent.field_name)

            # 编码
            tech_true.append(self.label_encoder.encode_tech(ent.true_tech_label))
            tech_pred.append(self.label_encoder.encode_tech(tech_lbl))
            sem_true.append(self.label_encoder.encode_sem(ent.true_sem_label))
            sem_pred.append(self.label_encoder.encode_sem(sem_lbl))

        latency = time.time() - start_time
        latency_per = latency * 1000 / max(len(entities), 1)

        tech_true = np.array(tech_true)
        tech_pred = np.array(tech_pred)
        sem_true = np.array(sem_true)
        sem_pred = np.array(sem_pred)

        calc = MetricsCalculator()

        result = EvaluationResult(
            tech_accuracy=calc.accuracy(tech_true, tech_pred),
            tech_recall=calc.recall(tech_true, tech_pred),
            tech_f1=calc.f1_score(tech_true, tech_pred),
            sem_accuracy=calc.accuracy(sem_true, sem_pred),
            sem_recall=calc.recall(sem_true, sem_pred),
            sem_f1=calc.f1_score(sem_true, sem_pred),
            overall_accuracy=(
                calc.accuracy(tech_true, tech_pred) + calc.accuracy(sem_true, sem_pred)
            )
            / 2,
            overall_recall=(
                calc.recall(tech_true, tech_pred) + calc.recall(sem_true, sem_pred)
            )
            / 2,
            overall_f1=(
                calc.f1_score(tech_true, tech_pred) + calc.f1_score(sem_true, sem_pred)
            )
            / 2,
            latency_ms=latency_per,
            reward=calc.compute_reward(
                (
                    calc.accuracy(tech_true, tech_pred)
                    + calc.accuracy(sem_true, sem_pred)
                )
                / 2,
                (calc.recall(tech_true, tech_pred) + calc.recall(sem_true, sem_pred))
                / 2,
                latency_per,
            ),
        )
        return result


# ============================================================
# 2. 单一模型法 (仅BERT) - 对比实验用
# ============================================================


class BertOnlyRecognizer(torch.nn.Module):
    """
    仅使用 BERT 的单一模型 (对比基线)
    不使用 TabNet 双流编码
    """

    def __init__(self, num_tech_labels: int, num_sem_labels: int):
        super().__init__()
        from model.dual_encoder import SimpleBERTEncoder

        self.bert = SimpleBERTEncoder()
        self.tech_head = torch.nn.Linear(self.bert.hidden_size, num_tech_labels)
        self.sem_head = torch.nn.Linear(self.bert.hidden_size, num_sem_labels)

    def forward(self, input_ids, attention_mask, stat_features=None, **kwargs):
        features = self.bert(input_ids, attention_mask)
        tech_logits = self.tech_head(features)
        sem_logits = self.sem_head(features)
        return {
            "features": features,
            "tech_logits": tech_logits,
            "tech_probs": torch.softmax(tech_logits, dim=-1),
            "sem_logits": sem_logits,
            "sem_probs": torch.softmax(sem_logits, dim=-1),
        }

    def evaluate(self, loader) -> EvaluationResult:
        """评估"""
        self.eval()
        calc = MetricsCalculator()

        all_tech_true = []
        all_tech_pred = []
        all_sem_true = []
        all_sem_pred = []
        total_latency = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in loader:
                start_t = time.time()
                out = self.forward(batch["input_ids"], batch["attention_mask"])
                batch_latency = time.time() - start_t

                tech_pred = out["tech_probs"].argmax(dim=-1).cpu().numpy()
                sem_pred = out["sem_probs"].argmax(dim=-1).cpu().numpy()

                all_tech_true.extend(batch["tech_labels"].cpu().numpy())
                all_tech_pred.extend(tech_pred)
                all_sem_true.extend(batch["sem_labels"].cpu().numpy())
                all_sem_pred.extend(sem_pred)
                total_latency += batch_latency
                num_batches += 1

        tech_true = np.array(all_tech_true)
        tech_pred = np.array(all_tech_pred)
        sem_true = np.array(all_sem_true)
        sem_pred = np.array(all_sem_pred)

        latency_per = (total_latency / num_batches) * 1000

        return EvaluationResult(
            tech_accuracy=calc.accuracy(tech_true, tech_pred),
            tech_recall=calc.recall(tech_true, tech_pred),
            tech_f1=calc.f1_score(tech_true, tech_pred),
            sem_accuracy=calc.accuracy(sem_true, sem_pred),
            sem_recall=calc.recall(sem_true, sem_pred),
            sem_f1=calc.f1_score(sem_true, sem_pred),
            overall_accuracy=(
                calc.accuracy(tech_true, tech_pred) + calc.accuracy(sem_true, sem_pred)
            )
            / 2,
            overall_recall=(
                calc.recall(tech_true, tech_pred) + calc.recall(sem_true, sem_pred)
            )
            / 2,
            overall_f1=(
                calc.f1_score(tech_true, tech_pred) + calc.f1_score(sem_true, sem_pred)
            )
            / 2,
            latency_ms=latency_per,
            reward=calc.compute_reward(
                (
                    calc.accuracy(tech_true, tech_pred)
                    + calc.accuracy(sem_true, sem_pred)
                )
                / 2,
                (calc.recall(tech_true, tech_pred) + calc.recall(sem_true, sem_pred))
                / 2,
                latency_per,
            ),
        )


# ============================================================
# 3. 固定权重法 (Fixed-Weight MLP-GNN)
# ============================================================


class FixedWeightRecognizer(torch.nn.Module):
    """
    固定权重法: 使用 MLP-GNN Hybrid 融合特征
    但权重固定为 (1/3, 1/3, 1/3)，不使用RL动态调权
    """

    def __init__(self, num_tech_labels: int, num_sem_labels: int):
        super().__init__()
        from model.mlp_gnn_hybrid import MLPGNNHybrid
        from model.rl_agent import FixedWeightStrategy
        from model.semantic_labeler import MultiModalSemanticLabeler

        self.semantic_labeler = MultiModalSemanticLabeler()
        self.feature_aggregator = MLPGNNHybrid()
        self.weight_strategy = FixedWeightStrategy()

    def set_graph(self, adj_norm):
        self.feature_aggregator.set_graph(adj_norm)

    def forward(self, input_ids, attention_mask, stat_features, node_indices=None):
        # 语义编码
        sem_out = self.semantic_labeler(input_ids, attention_mask, stat_features)
        features = sem_out["features"]

        # 特征融合
        agg_out = self.feature_aggregator(
            stat_features=stat_features,
            semantic_features=features,
            node_indices=node_indices,
        )

        # 固定权重融合
        w_stat, w_struct, w_sem = self.weight_strategy.get_weights()
        fused = (
            w_stat * agg_out["f_stat_processed"]
            + w_struct * agg_out["f_struct_processed"]
            + w_sem * agg_out["f_obj"]
        )

        return {
            "features": features,
            "fused": fused,
            "tech_logits": sem_out["tech_logits"],
            "tech_probs": sem_out["tech_probs"],
            "sem_logits": sem_out["sem_logits"],
            "sem_probs": sem_out["sem_probs"],
        }

    def evaluate(self, loader) -> EvaluationResult:
        """评估"""
        self.eval()
        calc = MetricsCalculator()

        all_tech_true = []
        all_tech_pred = []
        all_sem_true = []
        all_sem_pred = []
        total_latency = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in loader:
                start_t = time.time()
                out = self.forward(
                    batch["input_ids"],
                    batch["attention_mask"],
                    batch["stat_features"],
                    batch.get("node_indices"),
                )
                batch_latency = time.time() - start_t

                tech_pred = out["tech_probs"].argmax(dim=-1).cpu().numpy()
                sem_pred = out["sem_probs"].argmax(dim=-1).cpu().numpy()

                all_tech_true.extend(batch["tech_labels"].cpu().numpy())
                all_tech_pred.extend(tech_pred)
                all_sem_true.extend(batch["sem_labels"].cpu().numpy())
                all_sem_pred.extend(sem_pred)
                total_latency += batch_latency
                num_batches += 1

        tech_true = np.array(all_tech_true)
        tech_pred = np.array(all_tech_pred)
        sem_true = np.array(all_sem_true)
        sem_pred = np.array(all_sem_pred)

        latency_per = (total_latency / max(num_batches, 1)) * 1000

        return EvaluationResult(
            tech_accuracy=calc.accuracy(tech_true, tech_pred),
            tech_recall=calc.recall(tech_true, tech_pred),
            tech_f1=calc.f1_score(tech_true, tech_pred),
            sem_accuracy=calc.accuracy(sem_true, sem_pred),
            sem_recall=calc.recall(sem_true, sem_pred),
            sem_f1=calc.f1_score(sem_true, sem_pred),
            overall_accuracy=(
                calc.accuracy(tech_true, tech_pred) + calc.accuracy(sem_true, sem_pred)
            )
            / 2,
            overall_recall=(
                calc.recall(tech_true, tech_pred) + calc.recall(sem_true, sem_pred)
            )
            / 2,
            overall_f1=(
                calc.f1_score(tech_true, tech_pred) + calc.f1_score(sem_true, sem_pred)
            )
            / 2,
            latency_ms=latency_per,
            reward=calc.compute_reward(
                (
                    calc.accuracy(tech_true, tech_pred)
                    + calc.accuracy(sem_true, sem_pred)
                )
                / 2,
                (calc.recall(tech_true, tech_pred) + calc.recall(sem_true, sem_pred))
                / 2,
                latency_per,
            ),
        )

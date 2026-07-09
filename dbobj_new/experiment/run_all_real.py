#!/usr/bin/env python3
"""Run all experiments on real datasets: Chinook + Northwind + bd_new"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collections import Counter

import numpy as np
import torch

from data.preprocessing import (
    FieldMeta,
    LabelEncoder,
    MetaEntity,
    TextPreprocessor,
    compute_stat_features,
)
from data.real_dataset_importer import RealDatasetImporter
from data.synthetic_dataset import MetaEntityDataset, split_dataset
from experiment.baselines import (
    BertOnlyRecognizer,
    FixedWeightRecognizer,
    RuleBasedRecognizer,
)
from experiment.metrics import EvaluationResult, MetricsCalculator
from model.feature_aggregator import build_normalized_adjacency
from model.meta_object_recognizer import MetaObjectRecognizer

print("=" * 70)
print("  Full Experiment: Chinook + Northwind + bd_new")
print("  (Rule-based + BERT-Only + Fixed-Weight + Full Model)")
print("=" * 70)

label_encoder = LabelEncoder()
valid_sem = set(label_encoder.sem_labels)
valid_tech = set(label_encoder.tech_labels)

fallback = {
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
    "ID": "客户编号",
    "Id": "客户编号",
    "Ip": "IP地址",
    "IP": "IP地址",
    "Url": "其他",
    "url": "其他",
    "姓名": "客户姓名",
    "电话": "联系电话",
    "手机": "联系电话",
    "地址": "客户地址",
    "邮箱": "邮箱地址",
    "部门": "部门名称",
    "岗位": "岗位名称",
    "操作人": "操作人",
    "操作类型": "操作类型",
    "日志时间": "日志时间",
    "接口": "其他",
}

all_entities = []

# ===== Load Chinook =====
print("\nLoading Chinook...")
with open("data/selfgen/chinook_schema.json") as f:
    chinook = json.load(f)
importer = RealDatasetImporter()
for tname, info in chinook.items():
    if "sqlite_" in tname:
        continue
    for col in info["fields"]:
        tech = importer._infer_tech_label(col["field_name"], col.get("data_type", ""))
        sem = importer._infer_sem_label_auto(col["field_name"], tname)
        if sem not in valid_sem:
            sem = fallback.get(sem, "其他")
        fm = FieldMeta(
            table_name=tname,
            field_name=col["field_name"],
            data_type=col.get("data_type", "TEXT"),
            comment="",
            sample_values=[str(s) for s in col.get("sample_values", [])],
            is_primary_key=col.get("is_primary_key", False),
            total_count=col.get("row_count", 1000),
        )
        e = MetaEntity(
            table_name=tname,
            field_name=col["field_name"],
            field_meta=fm,
            raw_type=col.get("data_type", ""),
            true_tech_label=tech,
            true_sem_label=sem,
        )
        e.source = "chinook"
        all_entities.append(e)
print(f"  Chinook: {sum(1 for e in all_entities if e.source == 'chinook')} fields")

nc_before = len(all_entities)

# ===== Load Northwind =====
print("Loading Northwind...")
raw = importer.import_all()
for e in raw.get("northwind", []):
    e.source = "northwind"
    if e.true_sem_label not in valid_sem:
        e.true_sem_label = fallback.get(e.true_sem_label, "其他")
    if e.true_tech_label not in valid_tech:
        e.true_tech_label = "STRING"
    all_entities.append(e)
print(f"  Northwind: {len(all_entities) - nc_before} fields")

nb_before = len(all_entities)

# ===== Load bd_new =====
print("Loading bd_new...")
with open("data/selfgen/bd_new_schema.json") as f:
    bd_tables = json.load(f)
bd_cols = 0
for tname, info in bd_tables.items():
    for col in info["columns"]:
        ct = col["type"].upper()
        if "INT" in ct and "TINY" not in ct:
            tech = "INTEGER"
        elif "TINYINT" in ct:
            tech = "BOOLEAN"
        elif "DECIMAL" in ct or "FLOAT" in ct or "DOUBLE" in ct:
            tech = "FLOAT"
        elif "TIMESTAMP" in ct or "DATETIME" in ct:
            tech = "TIMESTAMP"
        elif "DATE" in ct:
            tech = "DATE"
        elif "CHAR" in ct or "VARCHAR" in ct or "TEXT" in ct:
            tech = "STRING"
        elif "BIGINT" in ct:
            tech = "BIGINT"
        else:
            tech = "STRING"

        cn_lower = col["name"].lower()
        cm_lower = col.get("comment", "").lower()
        sem = "其他"
        if any(k in cn_lower for k in ["id"]):
            sem = "客户编号"
        elif any(k in cn_lower for k in ["name", "姓名"]) or "姓名" in cm_lower:
            sem = "客户姓名"
        elif (
            any(k in cn_lower for k in ["phone", "电话", "手机", "tel"])
            or "电话" in cm_lower
        ):
            sem = "联系电话"
        elif any(k in cn_lower for k in ["email", "mail", "邮箱"]):
            sem = "邮箱地址"
        elif any(k in cn_lower for k in ["address", "addr", "地址"]):
            sem = "客户地址"
        elif cn_lower in ["ip", "ip_addr"]:
            sem = "IP地址"
        elif any(k in cn_lower for k in ["time", "date", "时间", "日期"]):
            sem = (
                "订单日期"
                if not any(k in cn_lower for k in ["create", "update"])
                else "日志时间"
            )
        elif any(k in cn_lower for k in ["status", "flag", "状态"]):
            sem = "订单状态"
        elif any(k in cn_lower for k in ["amount", "price", "金额", "cost", "fee"]):
            sem = "订单金额"
        elif any(k in cn_lower for k in ["type", "类型", "category"]):
            sem = "操作类型"
        elif any(k in cn_lower for k in ["dept", "部门"]):
            sem = "部门名称"
        elif any(k in cn_lower for k in ["vendor", "supplier", "供应商"]):
            sem = "供应商名称"
        elif any(k in cn_lower for k in ["code", "编码"]):
            sem = "产品编号"
        elif any(k in cn_lower for k in ["url"]):
            sem = "操作类型"

        if sem not in valid_sem:
            sem = fallback.get(sem, "其他")

        fm = FieldMeta(
            table_name=tname,
            field_name=col["name"],
            data_type=col["type"],
            comment=col.get("comment", ""),
            sample_values=[],
            is_primary_key=col.get("is_pk", False),
            total_count=1000,
        )
        e = MetaEntity(
            table_name=tname,
            field_name=col["name"],
            field_meta=fm,
            raw_type=col["type"],
            true_tech_label=tech,
            true_sem_label=sem,
        )
        e.source = "bd_new"
        all_entities.append(e)
        bd_cols += 1
print(f"  bd_new: {bd_cols} fields")

total = len(all_entities)
total_tables = len(set(e.table_name for e in all_entities))
print(f"\nTotal: {total} fields, {total_tables} tables")

# ===== Split =====
train, val, test = split_dataset(all_entities, seed=42)
print(f"Train/Val/Test: {len(train)}/{len(val)}/{len(test)}")

# ===== Compute stat features =====
print("\nComputing statistical features...")
stat_feat_dict = compute_stat_features(all_entities)

# ===== Build graph =====
print("Building schema graph...")
num_nodes = len(all_entities)
adj = torch.zeros(num_nodes, num_nodes)
table_fields = {}
for i, ent in enumerate(all_entities):
    key = f"{getattr(ent, 'source', '')}/{ent.table_name}"
    table_fields.setdefault(key, []).append(i)
for indices in table_fields.values():
    for i in indices:
        for j in indices:
            if i != j:
                adj[i, j] = 1.0
adj = adj + torch.eye(num_nodes)
degrees = adj.sum(dim=1)
deg_inv_sqrt = torch.pow(degrees, -0.5)
deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
adj_norm = torch.diag(deg_inv_sqrt) @ adj @ torch.diag(deg_inv_sqrt)
print(f"  Graph: {num_nodes} nodes, {int(adj.sum().item() - num_nodes)} edges")

# ===== Label distributions =====
tech_dist = Counter(e.true_tech_label for e in all_entities)
sem_dist = Counter(e.true_sem_label for e in all_entities if e.true_sem_label != "其他")
other_count = sum(1 for e in all_entities if e.true_sem_label == "其他")
num_tech = len(tech_dist)
num_sem = len(sem_dist)

# ===== Text preprocessor =====
text_preprocessor = TextPreprocessor(max_length=128)

# Build dataloaders
print("\nBuilding dataloaders...")


def make_loader(entities, batch_size, shuffle):
    ds = MetaEntityDataset(entities)

    def collate_fn(batch):
        input_ids_list, attention_mask_list = [], []
        tech_labels_list, sem_labels_list = [], []
        stat_features_list, node_indices_list = [], []
        for item in batch:
            idx = item["index"]
            ent = all_entities[idx]
            text = f"{ent.field_name} {ent.raw_type}"
            if hasattr(ent.field_meta, "comment") and ent.field_meta.comment:
                text += f" {ent.field_meta.comment}"
            tok = text_preprocessor.tokenize(text)
            input_ids_list.append(tok["input_ids"])
            attention_mask_list.append(tok["attention_mask"])
            tech_labels_list.append(item["tech_label"])
            sem_labels_list.append(item["sem_label"])
            fn = ent.field_name
            sf = stat_feat_dict.get(fn, np.zeros(16, dtype=np.float32))
            stat_features_list.append(sf)
            node_indices_list.append(idx)
        return {
            "input_ids": torch.cat(input_ids_list, dim=0),
            "attention_mask": torch.cat(attention_mask_list, dim=0),
            "tech_labels": torch.LongTensor(tech_labels_list),
            "sem_labels": torch.LongTensor(sem_labels_list),
            "stat_features": torch.FloatTensor(np.array(stat_features_list)),
            "node_indices": torch.LongTensor(node_indices_list),
        }

    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn, num_workers=0
    )


train_loader = make_loader(train, batch_size=32, shuffle=True)
val_loader = make_loader(val, batch_size=32, shuffle=False)
test_loader = make_loader(test, batch_size=32, shuffle=False)
print(
    f"  Train batches: {len(train_loader)}, Val: {len(val_loader)}, Test: {len(test_loader)}"
)

metrics = MetricsCalculator()

# ===== 1. Rule-based baseline =====
print("\n" + "=" * 60)
print("  [1] Rule-based Baseline")
print("=" * 60)
rule_recognizer = RuleBasedRecognizer()
rule_result = rule_recognizer.evaluate(test)
print(f"  {rule_result}")

# Use LabelEncoder full vocabulary for model output dimensions
num_tech_model = label_encoder.num_tech_labels
num_sem_model = label_encoder.num_sem_labels
print(f"Model output dims: tech={num_tech_model}, sem={num_sem_model}")
print("\n" + "=" * 60)
print("  [2] BERT-Only")
print("=" * 60)
bert_model = BertOnlyRecognizer(num_tech_model, num_sem_model)
bert_optimizer = torch.optim.Adam(bert_model.parameters(), lr=2e-5)
for epoch in range(10):
    bert_model.train()
    total_loss = 0.0
    n_batches = 0
    for batch in train_loader:
        bert_optimizer.zero_grad()
        out = bert_model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            stat_features=batch["stat_features"],
        )
        tech_loss = torch.nn.functional.cross_entropy(
            out["tech_logits"], batch["tech_labels"]
        )
        sem_loss = torch.nn.functional.cross_entropy(
            out["sem_logits"], batch["sem_labels"]
        )
        loss = tech_loss + sem_loss
        loss.backward()
        bert_optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    if (epoch + 1) % 5 == 0:
        print(f"  Epoch {epoch + 1}/10, Loss={total_loss / max(n_batches, 1):.4f}")

# Evaluate BERT-Only
bert_model.eval()
all_tech_true, all_tech_pred = [], []
all_sem_true, all_sem_pred = [], []
total_latency = 0.0
with torch.no_grad():
    for batch in test_loader:
        t0 = time.time()
        out = bert_model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            stat_features=batch["stat_features"],
        )
        total_latency += time.time() - t0
        all_tech_true.extend(batch["tech_labels"].cpu().numpy())
        all_tech_pred.extend(out["tech_probs"].argmax(-1).cpu().numpy())
        all_sem_true.extend(batch["sem_labels"].cpu().numpy())
        all_sem_pred.extend(out["sem_probs"].argmax(-1).cpu().numpy())
bert_lat = (total_latency / max(len(test_loader), 1)) * 1000
bert_tech_acc = metrics.accuracy(np.array(all_tech_true), np.array(all_tech_pred))
bert_sem_acc = metrics.accuracy(np.array(all_sem_true), np.array(all_sem_pred))
bert_overall = (bert_tech_acc + bert_sem_acc) / 2
bert_recall = (
    metrics.recall(np.array(all_tech_true), np.array(all_tech_pred))
    + metrics.recall(np.array(all_sem_true), np.array(all_sem_pred))
) / 2
bert_reward = metrics.compute_reward(bert_overall, bert_recall, bert_lat)
print(
    f"  BERT-Only: Tech={bert_tech_acc:.4f}, Sem={bert_sem_acc:.4f}, "
    f"Overall={bert_overall:.4f}, Lat={bert_lat:.2f}ms, Reward={bert_reward:.4f}"
)

# ===== 3. Fixed-Weight =====
print("\n" + "=" * 60)
print("  [3] Fixed-Weight")
print("=" * 60)
fixed_model = FixedWeightRecognizer(num_tech_model, num_sem_model)
fixed_model.set_graph(adj_norm)
fixed_optimizer = torch.optim.Adam(fixed_model.parameters(), lr=2e-5)
for epoch in range(10):
    fixed_model.train()
    total_loss = 0.0
    n_batches = 0
    for batch in train_loader:
        fixed_optimizer.zero_grad()
        out = fixed_model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            stat_features=batch["stat_features"],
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
        fixed_optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    if (epoch + 1) % 5 == 0:
        print(f"  Epoch {epoch + 1}/10, Loss={total_loss / max(n_batches, 1):.4f}")

# Evaluate Fixed-Weight
fixed_model.eval()
all_tech_true, all_tech_pred = [], []
all_sem_true, all_sem_pred = [], []
total_latency = 0.0
with torch.no_grad():
    for batch in test_loader:
        t0 = time.time()
        out = fixed_model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            stat_features=batch["stat_features"],
            node_indices=batch.get("node_indices"),
        )
        total_latency += time.time() - t0
        all_tech_true.extend(batch["tech_labels"].cpu().numpy())
        all_tech_pred.extend(out["tech_probs"].argmax(-1).cpu().numpy())
        all_sem_true.extend(batch["sem_labels"].cpu().numpy())
        all_sem_pred.extend(out["sem_probs"].argmax(-1).cpu().numpy())
fixed_lat = (total_latency / max(len(test_loader), 1)) * 1000
fixed_tech_acc = metrics.accuracy(np.array(all_tech_true), np.array(all_tech_pred))
fixed_sem_acc = metrics.accuracy(np.array(all_sem_true), np.array(all_sem_pred))
fixed_overall = (fixed_tech_acc + fixed_sem_acc) / 2
fixed_recall = (
    metrics.recall(np.array(all_tech_true), np.array(all_tech_pred))
    + metrics.recall(np.array(all_sem_true), np.array(all_sem_pred))
) / 2
fixed_reward = metrics.compute_reward(fixed_overall, fixed_recall, fixed_lat)
print(
    f"  Fixed-Weight: Tech={fixed_tech_acc:.4f}, Sem={fixed_sem_acc:.4f}, "
    f"Overall={fixed_overall:.4f}, Lat={fixed_lat:.2f}ms, Reward={fixed_reward:.4f}"
)

# ===== 4. Full Model (with DQN) =====
print("\n" + "=" * 60)
print("  [4] Full Model (with DQN)")
print("=" * 60)
full_model = MetaObjectRecognizer(use_rl=True)
full_model.set_graph(adj_norm)
full_optimizer = torch.optim.Adam(full_model.parameters(), lr=2e-5, weight_decay=1e-5)

best_val_acc = 0.0
patience = 0
for epoch in range(20):
    full_model.train()
    epoch_loss = 0.0
    n_batches = 0
    for batch in train_loader:
        full_optimizer.zero_grad()
        losses = full_model.compute_loss(batch)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(full_model.parameters(), 1.0)
        full_optimizer.step()
        epoch_loss += losses["loss"].item()
        n_batches += 1
        if full_model.use_rl and n_batches % 5 == 0:
            full_model.rl_update(
                losses.get("tech_acc", 0.5), losses.get("sem_acc", 0.3), 0.1
            )

    if (epoch + 1) % 5 == 0:
        # Validation
        full_model.eval()
        val_tech_true, val_tech_pred = [], []
        val_sem_true, val_sem_pred = [], []
        with torch.no_grad():
            for batch in val_loader:
                out = full_model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    stat_features=batch["stat_features"],
                    node_indices=batch.get("node_indices"),
                )
                val_tech_true.extend(batch["tech_labels"].cpu().numpy())
                val_tech_pred.extend(out["tech_probs"].argmax(-1).cpu().numpy())
                val_sem_true.extend(batch["sem_labels"].cpu().numpy())
                val_sem_pred.extend(out["sem_probs"].argmax(-1).cpu().numpy())
        val_acc = (
            metrics.accuracy(np.array(val_tech_true), np.array(val_tech_pred))
            + metrics.accuracy(np.array(val_sem_true), np.array(val_sem_pred))
        ) / 2
        w = (
            full_model.rl_trainer.current_weights
            if hasattr(full_model, "rl_trainer")
            else [0.33, 0.33, 0.33]
        )
        print(
            f"  Epoch {epoch + 1}/20, Loss={epoch_loss / max(n_batches, 1):.4f}, "
            f"Val Acc={val_acc:.4f}, W=({w[0]:.2f},{w[1]:.2f},{w[2]:.2f})"
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience = 0
        else:
            patience += 1
            if patience >= 10:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

# Evaluate Full Model
full_model.eval()
all_tech_true, all_tech_pred = [], []
all_sem_true, all_sem_pred = [], []
total_latency = 0.0
with torch.no_grad():
    for batch in test_loader:
        t0 = time.time()
        out = full_model(
            batch["input_ids"],
            batch["attention_mask"],
            batch["stat_features"],
            batch.get("node_indices"),
        )
        total_latency += time.time() - t0
        all_tech_true.extend(batch["tech_labels"].cpu().numpy())
        all_tech_pred.extend(out["tech_probs"].argmax(-1).cpu().numpy())
        all_sem_true.extend(batch["sem_labels"].cpu().numpy())
        all_sem_pred.extend(out["sem_probs"].argmax(-1).cpu().numpy())
full_lat = (total_latency / max(len(test_loader), 1)) * 1000
full_tech_acc = metrics.accuracy(np.array(all_tech_true), np.array(all_tech_pred))
full_sem_acc = metrics.accuracy(np.array(all_sem_true), np.array(all_sem_pred))
full_overall = (full_tech_acc + full_sem_acc) / 2
full_recall = (
    metrics.recall(np.array(all_tech_true), np.array(all_tech_pred))
    + metrics.recall(np.array(all_sem_true), np.array(all_sem_pred))
) / 2
full_reward = metrics.compute_reward(full_overall, full_recall, full_lat)
w = (
    full_model.rl_trainer.current_weights
    if hasattr(full_model, "rl_trainer")
    else [0.33, 0.33, 0.33]
)
print(
    f"  Full Model: Tech={full_tech_acc:.4f}, Sem={full_sem_acc:.4f}, "
    f"Overall={full_overall:.4f}, Lat={full_lat:.2f}ms, Reward={full_reward:.4f}"
)
print(f"  Final weights: ({w[0]:.2f},{w[1]:.2f},{w[2]:.2f})")

# ===== Save all results =====
results = {
    "dataset": "Chinook + Northwind + bd_new",
    "total_fields": total,
    "total_tables": total_tables,
    "sources": ["chinook", "northwind", "bd_new"],
    "tech_classes": num_tech,
    "sem_classes": num_sem,
    "other_fields": other_count,
    "train_size": len(train),
    "val_size": len(val),
    "test_size": len(test),
    "rule_based": {
        "tech_acc": rule_result.tech_accuracy,
        "sem_acc": rule_result.sem_accuracy,
        "overall_acc": rule_result.overall_accuracy,
        "latency_ms": rule_result.latency_ms,
        "reward": rule_result.reward,
    },
    "bert_only": {
        "tech_acc": bert_tech_acc,
        "sem_acc": bert_sem_acc,
        "overall_acc": bert_overall,
        "recall": bert_recall,
        "latency_ms": bert_lat,
        "reward": bert_reward,
    },
    "fixed_weight": {
        "tech_acc": fixed_tech_acc,
        "sem_acc": fixed_sem_acc,
        "overall_acc": fixed_overall,
        "recall": fixed_recall,
        "latency_ms": fixed_lat,
        "reward": fixed_reward,
    },
    "full_model": {
        "tech_acc": full_tech_acc,
        "sem_acc": full_sem_acc,
        "overall_acc": full_overall,
        "recall": full_recall,
        "latency_ms": full_lat,
        "reward": full_reward,
        "weights": list(w),
    },
}

os.makedirs("output/results", exist_ok=True)
with open("output/results/all_experiment_results.json", "w") as f:
    json.dump(results, f, indent=2, default=float)

print("\n" + "=" * 60)
print("  RESULTS SUMMARY")
print("=" * 60)
print(
    f"  Rule-based:    Tech={rule_result.tech_accuracy:.4f}, "
    f"Sem={rule_result.sem_accuracy:.4f}, "
    f"Overall={rule_result.overall_accuracy:.4f}, "
    f"Lat={rule_result.latency_ms:.4f}ms"
)
print(
    f"  BERT-Only:     Tech={bert_tech_acc:.4f}, Sem={bert_sem_acc:.4f}, "
    f"Overall={bert_overall:.4f}, Lat={bert_lat:.2f}ms, R={bert_reward:.4f}"
)
print(
    f"  Fixed-Weight:  Tech={fixed_tech_acc:.4f}, Sem={fixed_sem_acc:.4f}, "
    f"Overall={fixed_overall:.4f}, Lat={fixed_lat:.2f}ms, R={fixed_reward:.4f}"
)
print(
    f"  Full Model:    Tech={full_tech_acc:.4f}, Sem={full_sem_acc:.4f}, "
    f"Overall={full_overall:.4f}, Lat={full_lat:.2f}ms, R={full_reward:.4f}"
)
print(f"\nResults saved to output/results/all_experiment_results.json")

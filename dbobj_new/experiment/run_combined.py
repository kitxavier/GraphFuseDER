#!/usr/bin/env python3
"""Run full experiments with Chinook + Northwind + bd_new combined dataset"""

import json
import os
import pickle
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
from experiment.baselines import RuleBasedRecognizer
from experiment.metrics import EvaluationResult, MetricsCalculator
from model.feature_aggregator import build_normalized_adjacency

print("=" * 60)
print("  Full Experiment: Chinook + Northwind + bd_new")
print("=" * 60)

# ===== 1. DATA LOADING =====
label_encoder = LabelEncoder()
valid_sem = set(label_encoder.sem_labels)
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

# Load Chinook
print("Loading Chinook...")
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
print(f"  Chinook: {len([e for e in all_entities if e.source == 'chinook'])} fields")

nc_before = len(all_entities)

# Load Northwind
print("Loading Northwind...")
raw = importer.import_all()
for e in raw.get("northwind", []):
    e.source = "northwind"
    if e.true_sem_label not in valid_sem:
        e.true_sem_label = fallback.get(e.true_sem_label, "其他")
    all_entities.append(e)
print(f"  Northwind: {len(all_entities) - nc_before} fields")

nb_before = len(all_entities)

# Load bd_new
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
            if any(k in cn_lower for k in ["create", "update"]):
                sem = "日志时间"
            else:
                sem = "订单日期"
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
print(
    f"\nTotal: {len(all_entities)} fields ({len(set(e.source for e in all_entities))} sources)"
)

# ===== 2. STATS =====
tech_dist = Counter(e.true_tech_label for e in all_entities)
sem_dist = Counter(e.true_sem_label for e in all_entities if e.true_sem_label != "其他")
other_count = sum(1 for e in all_entities if e.true_sem_label == "其他")
print(f"\nTech labels: {len(tech_dist)} classes - {dict(tech_dist)}")
print(f"Sem labels: {len(sem_dist)} meaningful + Other={other_count}")
print(f"Tables: {len(set(e.table_name for e in all_entities))}")

# ===== 2b. LABEL ANALYSIS OUTPUT =====
print()
print("=" * 60)
print("  Technical Label Classes ({} total)".format(len(tech_dist)))
print("=" * 60)
tech_desc = {
    'STRING': 'Character-based (VARCHAR, CHAR, TEXT)',
    'INTEGER': 'Integer numeric (INT, SMALLINT)',
    'FLOAT': 'Floating-point (DECIMAL, NUMERIC, FLOAT, DOUBLE)',
    'DATE': 'Date without time',
    'TIMESTAMP': 'Date+time (TIMESTAMP, DATETIME)',
    'BOOLEAN': 'Boolean flag (TINYINT(1), BOOL)',
    'BIGINT': 'Large integer (BIGINT)',
}
for label, count in tech_dist.most_common():
    pct = 100 * count / len(all_entities)
    desc = tech_desc.get(label, 'Other')
    print(f"  {label:12s}: {count:5d} ({pct:5.1f}%) - {desc}")

print()
print("=" * 60)
print("  Business Semantic Label Classes ({} meaningful + {} Other)".format(len(sem_dist), other_count))
print("=" * 60)
for label, count in sem_dist.most_common():
    pct = 100 * count / len(all_entities)
    bar = chr(9608) * int(pct)
    print(f"  {label:12s}: {count:5d} ({pct:5.1f}%) {bar}")
print(f"  {'Other':12s}: {other_count:5d} ({100*other_count/len(all_entities):5.1f}%)")

# Per-source breakdown
print()
print("=" * 60)
print("  Label Distribution by Data Source")
print("=" * 60)
for src in sorted(set(e.source for e in all_entities)):
    src_ents = [e for e in all_entities if e.source == src]
    if not src_ents: continue
    st = Counter(e.true_tech_label for e in src_ents)
    ss = Counter(e.true_sem_label for e in src_ents if e.true_sem_label != chr(20854)+chr(20182))
    so = sum(1 for e in src_ents if e.true_sem_label == chr(20854)+chr(20182))
    print(f"  [{src}] {len(src_ents)} fields:")
    print(f"    Tech: {', '.join(f'{k}({v})' for k,v in st.most_common())}")
    print(f"    Sem: {', '.join(f'{k}({v})' for k,v in ss.most_common(8))}, Other({so})")

# ===== 3. SPLIT & RULE-BASED =====
train, val, test = split_dataset(all_entities, seed=42)
print(f"\nTrain/Val/Test: {len(train)}/{len(val)}/{len(test)}")

rule = RuleBasedRecognizer()
result = rule.evaluate(test)
print(f"\nRule-based baseline:")
print(f"  {result}")

# ===== 4. SAVE RESULTS =====
results = {
    "dataset": "Chinook + Northwind + bd_new",
    "total_fields": len(all_entities),
    "total_tables": len(set(e.table_name for e in all_entities)),
    "sources": list(set(e.source for e in all_entities)),
    "tech_classes": len(tech_dist),
    "sem_classes": len(sem_dist),
    "other_fields": other_count,
    "train_size": len(train),
    "val_size": len(val),
    "test_size": len(test),
    "rule_based": {
        "tech_acc": result.tech_accuracy,
        "sem_acc": result.sem_accuracy,
        "overall_acc": result.overall_accuracy,
        "latency_ms": result.latency_ms,
        "reward": result.reward,
    },
}

# Save
with open("output/results/combined_experiment_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to output/results/combined_experiment_results.json")
print(json.dumps(results["rule_based"], indent=2))

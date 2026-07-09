#!/usr/bin/env python3
"""Extended experiment: add DL methods on combined 3-DB dataset"""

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
from experiment.metrics import MetricsCalculator

print("=" * 60)
print("  Extended Experiment: DL methods on Combined 3-DB")
print("=" * 60)

# ===== Load data (same as run_combined.py) =====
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
importer = RealDatasetImporter()

# Chinook
with open("data/selfgen/chinook_schema.json") as f:
    chinook = json.load(f)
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

# Northwind
raw = importer.import_all()
for e in raw.get("northwind", []):
    e.source = "northwind"
    if e.true_sem_label not in valid_sem:
        e.true_sem_label = fallback.get(e.true_sem_label, "其他")
    all_entities.append(e)

# bd_new
with open("data/selfgen/bd_new_schema.json") as f:
    bd_tables = json.load(f)
for tname, info in bd_tables.items():
    for col in info["columns"]:
        ct = col["type"].upper()
        if "TINYINT" in ct:
            tech = "BOOLEAN"
        elif "BIGINT" in ct:
            tech = "BIGINT"
        elif "INT" in ct:
            tech = "INTEGER"
        elif "DECIMAL" in ct or "FLOAT" in ct or "DOUBLE" in ct:
            tech = "FLOAT"
        elif "TIMESTAMP" in ct or "DATETIME" in ct:
            tech = "TIMESTAMP"
        elif "DATE" in ct:
            tech = "DATE"
        elif "CHAR" in ct or "VARCHAR" in ct or "TEXT" in ct:
            tech = "STRING"
        else:
            tech = "STRING"
        cn = col["name"].lower()
        cm = col.get("comment", "").lower()
        sem = "其他"
        if any(k in cn for k in ["id"]):
            sem = "客户编号"
        elif any(k in cn for k in ["name", "姓名"]) or "姓名" in cm:
            sem = "客户姓名"
        elif any(k in cn for k in ["phone", "电话", "手机", "tel"]) or "电话" in cm:
            sem = "联系电话"
        elif any(k in cn for k in ["email", "mail", "邮箱"]):
            sem = "邮箱地址"
        elif any(k in cn for k in ["address", "addr", "地址"]):
            sem = "客户地址"
        elif cn in ["ip", "ip_addr"]:
            sem = "IP地址"
        elif any(k in cn for k in ["time", "date", "时间", "日期"]):
            sem = "订单日期"
        elif any(k in cn for k in ["status", "flag", "状态"]):
            sem = "订单状态"
        elif any(k in cn for k in ["amount", "price", "金额", "cost", "fee"]):
            sem = "订单金额"
        elif any(k in cn for k in ["type", "类型", "category"]):
            sem = "操作类型"
        elif any(k in cn for k in ["dept", "部门"]):
            sem = "部门名称"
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

total = len(all_entities)
print(f"Loaded {total} fields from {len(set(e.source for e in all_entities))} sources")

# ===== Split =====
train, val, test = split_dataset(all_entities, seed=42)
print(f"Train/Val/Test: {len(train)}/{len(val)}/{len(test)}")

# ===== Compute stat features & build graph =====
print("Computing stats and graph...")
stat_feat_dict = compute_stat_features(all_entities)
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

# ===== Build dataloaders =====
text_prep = TextPreprocessor(max_length=128)


def make_loader(entities, batch_size, shuffle):
    ds = MetaEntityDataset(entities)

    def collate_fn(batch):
        iids, ams, tls, sls, sfs, nis = [], [], [], [], [], []
        for item in batch:
            idx = item["index"]
            ent = all_entities[idx]
            text = f"{ent.field_name} {ent.raw_type}"
            if hasattr(ent.field_meta, "comment") and ent.field_meta.comment:
                text += f" {ent.field_meta.comment}"
            tok = text_prep.tokenize(text)
            iids.append(tok["input_ids"])
            ams.append(tok["attention_mask"])
            tls.append(item["tech_label"])
            sls.append(item["sem_label"])
            sfs.append(
                stat_feat_dict.get(ent.field_name, np.zeros(16, dtype=np.float32))
            )
            nis.append(idx)
        return {
            "input_ids": torch.cat(iids, dim=0),
            "attention_mask": torch.cat(ams, dim=0),
            "tech_labels": torch.LongTensor(tls),
            "sem_labels": torch.LongTensor(sls),
            "stat_features": torch.FloatTensor(np.array(sfs)),
            "node_indices": torch.LongTensor(nis),
        }

    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn, num_workers=0
    )


# Use label encoder vocab sizes
num_tech = label_encoder.num_tech_labels
num_sem = label_encoder.num_sem_labels
train_loader = make_loader(train, batch_size=32, shuffle=True)
test_loader = make_loader(test, batch_size=32, shuffle=False)
print(f"Tech classes: {num_tech}, Sem classes: {num_sem}")

metrics = MetricsCalculator()
results = {}

# ===== Rule-based =====
print("\n[1] Rule-based...")
rule = RuleBasedRecognizer()
t0 = time.time()
r = rule.evaluate(test)
results["rule_based"] = {
    "tech_acc": r.tech_accuracy,
    "sem_acc": r.sem_accuracy,
    "overall_acc": r.overall_accuracy,
    "latency_ms": r.latency_ms,
    "reward": r.reward,
}
print(f"  {r}")

# ===== BERT-Only =====
print("\n[2] BERT-Only...")
bert = BertOnlyRecognizer(num_tech, num_sem)
opt = torch.optim.Adam(bert.parameters(), lr=2e-5)
for ep in range(10):
    bert.train()
    loss_sum = 0
    nb = 0
    for b in train_loader:
        opt.zero_grad()
        out = bert(
            input_ids=b["input_ids"],
            attention_mask=b["attention_mask"],
            stat_features=b["stat_features"],
        )
        loss = torch.nn.functional.cross_entropy(
            out["tech_logits"], b["tech_labels"]
        ) + torch.nn.functional.cross_entropy(out["sem_logits"], b["sem_labels"])
        loss.backward()
        opt.step()
        loss_sum += loss.item()
        nb += 1
    if (ep + 1) % 5 == 0:
        print(f"  Epoch {ep + 1}/10, Loss={loss_sum / max(nb, 1):.4f}")

bert.eval()
tts, tps, sts, sps = [], [], [], []
t0 = time.time()
with torch.no_grad():
    for b in test_loader:
        out = bert(
            input_ids=b["input_ids"],
            attention_mask=b["attention_mask"],
            stat_features=b["stat_features"],
        )
        tts.extend(b["tech_labels"].cpu().numpy())
        tps.extend(out["tech_probs"].argmax(-1).cpu().numpy())
        sts.extend(b["sem_labels"].cpu().numpy())
        sps.extend(out["sem_probs"].argmax(-1).cpu().numpy())
lat = (time.time() - t0) / max(len(test_loader), 1) * 1000
ta = metrics.accuracy(np.array(tts), np.array(tps))
sa = metrics.accuracy(np.array(sts), np.array(sps))
oa = (ta + sa) / 2
rec = (
    metrics.recall(np.array(tts), np.array(tps))
    + metrics.recall(np.array(sts), np.array(sps))
) / 2
results["bert_only"] = {
    "tech_acc": ta,
    "sem_acc": sa,
    "overall_acc": oa,
    "latency_ms": lat,
    "reward": metrics.compute_reward(oa, rec, lat),
}
print(f"  Tech={ta:.4f} Sem={sa:.4f} Overall={oa:.4f} Lat={lat:.1f}ms")

# ===== Fixed-Weight =====
print("\n[3] Fixed-Weight...")
fixed = FixedWeightRecognizer(num_tech, num_sem)
fixed.set_graph(adj_norm)
opt = torch.optim.Adam(fixed.parameters(), lr=2e-5)
for ep in range(10):
    fixed.train()
    loss_sum = 0
    nb = 0
    for b in train_loader:
        opt.zero_grad()
        out = fixed(
            input_ids=b["input_ids"],
            attention_mask=b["attention_mask"],
            stat_features=b["stat_features"],
            node_indices=b.get("node_indices"),
        )
        loss = torch.nn.functional.cross_entropy(
            out["tech_logits"], b["tech_labels"]
        ) + torch.nn.functional.cross_entropy(out["sem_logits"], b["sem_labels"])
        loss.backward()
        opt.step()
        loss_sum += loss.item()
        nb += 1
    if (ep + 1) % 5 == 0:
        print(f"  Epoch {ep + 1}/10, Loss={loss_sum / max(nb, 1):.4f}")

fixed.eval()
tts, tps, sts, sps = [], [], [], []
t0 = time.time()
with torch.no_grad():
    for b in test_loader:
        out = fixed(
            input_ids=b["input_ids"],
            attention_mask=b["attention_mask"],
            stat_features=b["stat_features"],
            node_indices=b.get("node_indices"),
        )
        tts.extend(b["tech_labels"].cpu().numpy())
        tps.extend(out["tech_probs"].argmax(-1).cpu().numpy())
        sts.extend(b["sem_labels"].cpu().numpy())
        sps.extend(out["sem_probs"].argmax(-1).cpu().numpy())
lat = (time.time() - t0) / max(len(test_loader), 1) * 1000
ta = metrics.accuracy(np.array(tts), np.array(tps))
sa = metrics.accuracy(np.array(sts), np.array(sps))
oa = (ta + sa) / 2
rec = (
    metrics.recall(np.array(tts), np.array(tps))
    + metrics.recall(np.array(sts), np.array(sps))
) / 2
results["fixed_weight"] = {
    "tech_acc": ta,
    "sem_acc": sa,
    "overall_acc": oa,
    "latency_ms": lat,
    "reward": metrics.compute_reward(oa, rec, lat),
}
print(f"  Tech={ta:.4f} Sem={sa:.4f} Overall={oa:.4f} Lat={lat:.1f}ms")

# ===== Full Model =====
print("\n[4] Full Model (Ours)...")
from model.meta_object_recognizer import MetaObjectRecognizer

full = MetaObjectRecognizer(use_rl=True)
full.set_graph(adj_norm)
opt = torch.optim.Adam(full.parameters(), lr=2e-5, weight_decay=1e-5)
for ep in range(10):
    full.train()
    loss_sum = 0
    nb = 0
    for b in train_loader:
        opt.zero_grad()
        losses = full.compute_loss(b)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(full.parameters(), 1.0)
        opt.step()
        loss_sum += losses["loss"].item()
        nb += 1
        if full.use_rl and nb % 5 == 0:
            full.rl_update(losses.get("tech_acc", 0.5), losses.get("sem_acc", 0.3), 0.1)
    if (ep + 1) % 5 == 0:
        print(f"  Epoch {ep + 1}/10, Loss={loss_sum / max(nb, 1):.4f}")

full.eval()
tts, tps, sts, sps = [], [], [], []
t0 = time.time()
with torch.no_grad():
    for b in test_loader:
        out = full(
            input_ids=b["input_ids"],
            attention_mask=b["attention_mask"],
            stat_features=b["stat_features"],
            node_indices=b.get("node_indices"),
        )
        tts.extend(b["tech_labels"].cpu().numpy())
        tps.extend(out["tech_probs"].argmax(-1).cpu().numpy())
        sts.extend(b["sem_labels"].cpu().numpy())
        sps.extend(out["sem_probs"].argmax(-1).cpu().numpy())
lat = (time.time() - t0) / max(len(test_loader), 1) * 1000
ta = metrics.accuracy(np.array(tts), np.array(tps))
sa = metrics.accuracy(np.array(sts), np.array(sps))
oa = (ta + sa) / 2
rec = (
    metrics.recall(np.array(tts), np.array(tps))
    + metrics.recall(np.array(sts), np.array(sps))
) / 2
w = (
    full.rl_trainer.current_weights
    if hasattr(full, "rl_trainer")
    else [0.33, 0.33, 0.33]
)
results["full_model"] = {
    "tech_acc": ta,
    "sem_acc": sa,
    "overall_acc": oa,
    "latency_ms": lat,
    "reward": metrics.compute_reward(oa, rec, lat),
    "weights": list(w),
}
print(f"  Tech={ta:.4f} Sem={sa:.4f} Overall={oa:.4f} Lat={lat:.1f}ms")

# ===== Save =====
os.makedirs("output/results", exist_ok=True)
with open("output/results/combined_dl_results.json", "w") as f:
    json.dump(
        {
            "dataset": "Chinook+Northwind+bd_new",
            "total_fields": total,
            "results": results,
        },
        f,
        indent=2,
        default=float,
    )
print(f"\nResults saved. Summary:")
for name, r in results.items():
    print(
        f"  {name:15s}: Overall={r['overall_acc']:.4f} Lat={r['latency_ms']:.1f}ms Reward={r['reward']:.4f}"
    )

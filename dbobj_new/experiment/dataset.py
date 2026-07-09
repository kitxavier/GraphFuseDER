"""
实验数据集封装
将合成数据转换为模型可用的 PyTorch Dataset / DataLoader
"""

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.utils.data as data

from config.config import cfg
from data.preprocessing import (
    LabelEncoder,
    MetaEntity,
    TextPreprocessor,
    compute_stat_features,
)
from data.synthetic_dataset import (
    MetaEntityDataset,
    SyntheticDatasetGenerator,
    get_few_shot_subset,
    split_dataset,
)
from model.feature_aggregator import build_normalized_adjacency

# ============================================================
# 实验数据集
# ============================================================


class ExperimentDataset:
    """
    实验数据集
    封装数据生成、预处理、DataLoader创建

    用法:
        dataset = ExperimentDataset()
        train_loader, val_loader, test_loader = dataset.get_dataloaders()
    """

    def __init__(self, scenario: str = "all", seed: int = 42):
        self.scenario = scenario
        self.seed = seed
        self.generator = SyntheticDatasetGenerator(seed)
        self.text_preprocessor = TextPreprocessor(cfg.dual_encoder.bert_max_length)
        self.label_encoder = LabelEncoder()

        # 生成数据
        self.raw_data = self._generate_data()
        self.entities = self._flatten_entities(self.raw_data)

        # 计算统计特征
        self.stat_feat_dict = compute_stat_features(self.entities)

        # 构建图结构
        self.adj_norm = self._build_graph()
        self.edge_info = self._collect_edge_info()

        # 训练/验证/测试分割
        self.train_entities, self.val_entities, self.test_entities = self._split()

        # 少样本子集
        self.few_shot_entities = get_few_shot_subset(
            self.train_entities, cfg.data.few_shot_samples, seed
        )

    def _generate_data(self) -> Dict[str, List[MetaEntity]]:
        """生成数据"""
        if self.scenario == "all":
            return self.generator.generate_all()
        else:
            return {self.scenario: self.generator.generate_scenario(self.scenario)}

    def _flatten_entities(self, data: Dict[str, List[MetaEntity]]) -> List[MetaEntity]:
        """展平所有实体"""
        entities = []
        for scenario_name, scenario_entities in data.items():
            for ent in scenario_entities:
                ent.scenario = scenario_name  # 动态添加场景属性
                entities.append(ent)
        return entities

    def _build_graph(self) -> torch.Tensor:
        """构建图邻接矩阵"""
        all_edges = []
        # 对所有场景构建边
        for scenario in cfg.data.scenarios:
            scenario_entities = [
                e for e in self.entities if getattr(e, "scenario", "") == scenario
            ]
            if scenario_entities:
                edges = self.generator.build_graph_edges(scenario, scenario_entities)
                all_edges.extend(edges)

        num_nodes = len(self.entities)
        adj_norm = build_normalized_adjacency(num_nodes, all_edges)
        return adj_norm

    def _collect_edge_info(self) -> Dict:
        """收集边信息"""
        return {"num_nodes": len(self.entities)}

    def _split(self) -> Tuple[List[MetaEntity], List[MetaEntity], List[MetaEntity]]:
        """分割数据集"""
        return split_dataset(self.entities, cfg.data.split_ratios, self.seed)

    def _collate_fn(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """批处理函数"""
        input_ids_list = []
        attention_mask_list = []
        tech_labels_list = []
        sem_labels_list = []
        stat_features_list = []
        node_indices_list = []

        for item in batch:
            # 文本预处理
            text = item["text"]
            tokenized = self.text_preprocessor.tokenize(text)
            input_ids_list.append(tokenized["input_ids"])
            attention_mask_list.append(tokenized["attention_mask"])

            # 标签
            tech_labels_list.append(item["tech_label"])
            sem_labels_list.append(item["sem_label"])

            # 统计特征
            idx = item["index"]
            ent = self.entities[idx]
            if ent.field_meta.field_name in self.stat_feat_dict:
                stat_feat = self.stat_feat_dict[ent.field_meta.field_name]
            else:
                stat_feat = np.zeros(cfg.feature_aggregator.stat_feature_dim)
            stat_features_list.append(stat_feat)

            node_indices_list.append(idx)

        # 堆叠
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

    def _create_loader(
        self, entities: List[MetaEntity], batch_size: int, shuffle: bool
    ) -> data.DataLoader:
        """创建 DataLoader"""
        dataset_obj = MetaEntityDataset(entities)
        return data.DataLoader(
            dataset_obj,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self._collate_fn,
            num_workers=0,
        )

    def get_dataloaders(
        self,
    ) -> Tuple[data.DataLoader, data.DataLoader, data.DataLoader]:
        """获取训练/验证/测试 DataLoader"""
        train_loader = self._create_loader(
            self.train_entities, cfg.experiment.batch_size, shuffle=True
        )
        val_loader = self._create_loader(
            self.val_entities, cfg.experiment.batch_size, shuffle=False
        )
        test_loader = self._create_loader(
            self.test_entities, cfg.experiment.batch_size, shuffle=False
        )
        return train_loader, val_loader, test_loader

    def get_few_shot_loader(self) -> data.DataLoader:
        """获取少样本 DataLoader"""
        return self._create_loader(
            self.few_shot_entities, min(16, len(self.few_shot_entities)), shuffle=True
        )

    def get_train_val_test_entities(self):
        """获取训练/验证/测试实体列表"""
        return self.train_entities, self.val_entities, self.test_entities

    @property
    def num_nodes(self) -> int:
        return len(self.entities)

    @property
    def num_tech_labels(self) -> int:
        return self.label_encoder.num_tech_labels

    @property
    def num_sem_labels(self) -> int:
        return self.label_encoder.num_sem_labels

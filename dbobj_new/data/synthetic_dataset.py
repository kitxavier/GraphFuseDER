"""
合成数据集生成器
生成符合多业务场景（金融、电商、医疗）的模拟元数据，用于实验验证
"""

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from config.config import cfg
from data.preprocessing import FieldMeta, LabelEncoder, MetaEntity, TableMeta

# ============================================================
# 业务场景定义
# ============================================================

# 金融场景字段模板
FINANCE_TABLES = {
    "customer_info": {
        "comment": "客户基本信息表",
        "fields": [
            (
                "cust_id",
                "VARCHAR(32)",
                "客户编号",
                ["C001", "C002", "C003", "C004"],
                True,
                "客户编号",
            ),
            (
                "cust_name",
                "VARCHAR(100)",
                "客户姓名",
                ["张三", "李四", "王五"],
                False,
                "客户姓名",
            ),
            (
                "id_card",
                "VARCHAR(18)",
                "身份证号",
                ["110101199001011234", "320102198506157890"],
                False,
                "身份证号",
            ),
            (
                "phone",
                "VARCHAR(20)",
                "联系电话",
                ["13800138000", "13912345678"],
                False,
                "联系电话",
            ),
            (
                "email",
                "VARCHAR(100)",
                "邮箱地址",
                ["zhang@example.com", "li@bank.com"],
                False,
                "邮箱地址",
            ),
            (
                "address",
                "VARCHAR(500)",
                "客户地址",
                ["北京市朝阳区...", "上海市浦东新区..."],
                False,
                "客户地址",
            ),
            ("gender", "CHAR(1)", "性别", ["M", "F", "M"], False, "性别"),
            (
                "birth_date",
                "DATE",
                "出生日期",
                ["1990-01-01", "1985-06-15"],
                False,
                "出生日期",
            ),
            (
                "cust_type",
                "VARCHAR(20)",
                "客户类型",
                ["个人", "企业", "个人"],
                False,
                "其他",
            ),
        ],
    },
    "account_info": {
        "comment": "账户信息表",
        "fields": [
            (
                "acct_id",
                "VARCHAR(32)",
                "账户编号",
                ["A10001", "A10002", "A10003"],
                True,
                "客户编号",
            ),
            (
                "cust_id",
                "VARCHAR(32)",
                "客户编号",
                ["C001", "C002", "C003"],
                False,
                "客户编号",
            ),
            (
                "acct_type",
                "VARCHAR(20)",
                "账户类型",
                ["储蓄账户", "信用卡账户", "贷款账户"],
                False,
                "其他",
            ),
            (
                "open_date",
                "DATE",
                "开户日期",
                ["2020-01-15", "2021-03-20", "2022-06-01"],
                False,
                "订单日期",
            ),
            (
                "balance",
                "DECIMAL(18,2)",
                "账户余额",
                ["100000.00", "50000.00", "250000.00"],
                False,
                "订单金额",
            ),
            ("currency", "CHAR(3)", "币种", ["CNY", "USD", "CNY"], False, "其他"),
            (
                "status",
                "VARCHAR(10)",
                "账户状态",
                ["正常", "冻结", "注销"],
                False,
                "订单状态",
            ),
        ],
    },
    "transaction_log": {
        "comment": "交易流水表",
        "fields": [
            (
                "txn_id",
                "VARCHAR(64)",
                "交易流水号",
                ["T20230101001", "T20230101002"],
                True,
                "交易流水号",
            ),
            (
                "acct_id",
                "VARCHAR(32)",
                "账户编号",
                ["A10001", "A10002"],
                False,
                "客户编号",
            ),
            (
                "txn_type",
                "VARCHAR(20)",
                "交易类型",
                ["存款", "取款", "转账", "消费"],
                False,
                "操作类型",
            ),
            (
                "txn_amount",
                "DECIMAL(18,2)",
                "交易金额",
                ["1000.00", "50000.00", "200.00"],
                False,
                "交易金额",
            ),
            (
                "txn_time",
                "TIMESTAMP",
                "交易时间",
                ["2023-01-01 10:00:00", "2023-01-02 14:30:00"],
                False,
                "交易时间",
            ),
            (
                "counterparty",
                "VARCHAR(100)",
                "交易对手",
                ["商户A", "个人B", "公司C"],
                False,
                "供应商名称",
            ),
            (
                "remark",
                "VARCHAR(500)",
                "交易备注",
                ["工资入账", "购物消费", "转账给朋友"],
                False,
                "其他",
            ),
        ],
    },
    "loan_info": {
        "comment": "贷款信息表",
        "fields": [
            (
                "loan_id",
                "VARCHAR(32)",
                "贷款编号",
                ["L001", "L002", "L003"],
                True,
                "合同编号",
            ),
            ("cust_id", "VARCHAR(32)", "客户编号", ["C001", "C002"], False, "客户编号"),
            (
                "loan_amount",
                "DECIMAL(18,2)",
                "贷款金额",
                ["500000.00", "1000000.00", "200000.00"],
                False,
                "合同金额",
            ),
            ("loan_term", "INT", "贷款期限(月)", [12, 24, 36, 60], False, "其他"),
            (
                "interest_rate",
                "DECIMAL(5,2)",
                "贷款利率",
                ["4.35", "4.75", "5.00"],
                False,
                "其他",
            ),
            (
                "start_date",
                "DATE",
                "贷款起始日",
                ["2023-01-01", "2023-03-15", "2023-06-01"],
                False,
                "合同日期",
            ),
            (
                "end_date",
                "DATE",
                "贷款到期日",
                ["2024-01-01", "2025-03-15", "2026-06-01"],
                False,
                "合同日期",
            ),
            (
                "collateral",
                "VARCHAR(200)",
                "抵押物",
                ["房产", "车辆", "无"],
                False,
                "其他",
            ),
            (
                "loan_status",
                "VARCHAR(10)",
                "贷款状态",
                ["正常", "逾期", "结清", "核销"],
                False,
                "合同状态",
            ),
        ],
    },
}

# 电商场景字段模板
ECOMMERCE_TABLES = {
    "product_info": {
        "comment": "商品信息表",
        "fields": [
            (
                "prod_id",
                "VARCHAR(32)",
                "产品编号",
                ["P10001", "P10002", "P10003"],
                True,
                "产品编号",
            ),
            (
                "prod_name",
                "VARCHAR(200)",
                "产品名称",
                ["智能手机", "笔记本电脑", "蓝牙耳机"],
                False,
                "产品名称",
            ),
            (
                "category",
                "VARCHAR(50)",
                "产品分类",
                ["电子产品", "电子产品", "配件"],
                False,
                "产品分类",
            ),
            (
                "unit_price",
                "DECIMAL(10,2)",
                "产品单价",
                ["4999.00", "8999.00", "299.00"],
                False,
                "产品单价",
            ),
            ("stock_qty", "INT", "库存数量", [1000, 500, 3000], False, "库存数量"),
            (
                "supplier_id",
                "VARCHAR(32)",
                "供应商编号",
                ["S001", "S002", "S001"],
                False,
                "供应商编号",
            ),
            (
                "status",
                "VARCHAR(10)",
                "商品状态",
                ["上架", "下架", "预售"],
                False,
                "订单状态",
            ),
        ],
    },
    "order_info": {
        "comment": "订单主表",
        "fields": [
            (
                "order_id",
                "VARCHAR(32)",
                "订单编号",
                ["O20230101001", "O20230101002"],
                True,
                "订单编号",
            ),
            ("cust_id", "VARCHAR(32)", "客户编号", ["C001", "C002"], False, "客户编号"),
            (
                "order_date",
                "DATETIME",
                "订单日期",
                ["2023-01-01 10:00:00", "2023-01-02 14:30:00"],
                False,
                "订单日期",
            ),
            (
                "total_amount",
                "DECIMAL(12,2)",
                "订单总金额",
                ["5998.00", "8999.00"],
                False,
                "订单金额",
            ),
            (
                "order_status",
                "VARCHAR(10)",
                "订单状态",
                ["已支付", "已发货", "已完成", "已取消"],
                False,
                "订单状态",
            ),
            (
                "shipping_addr",
                "VARCHAR(500)",
                "收货地址",
                ["北京市海淀区...", "上海市徐汇区..."],
                False,
                "客户地址",
            ),
            (
                "shipping_phone",
                "VARCHAR(20)",
                "联系电话",
                ["13800138000", "13912345678"],
                False,
                "联系电话",
            ),
        ],
    },
    "order_detail": {
        "comment": "订单明细表",
        "fields": [
            (
                "detail_id",
                "VARCHAR(32)",
                "明细编号",
                ["D001", "D002", "D003"],
                True,
                "订单编号",
            ),
            (
                "order_id",
                "VARCHAR(32)",
                "订单编号",
                ["O20230101001", "O20230101002"],
                False,
                "订单编号",
            ),
            (
                "prod_id",
                "VARCHAR(32)",
                "产品编号",
                ["P10001", "P10002", "P10003"],
                False,
                "产品编号",
            ),
            ("quantity", "INT", "数量", [1, 2, 1], False, "库存数量"),
            (
                "unit_price",
                "DECIMAL(10,2)",
                "单价",
                ["4999.00", "8999.00", "299.00"],
                False,
                "产品单价",
            ),
            (
                "subtotal",
                "DECIMAL(12,2)",
                "小计金额",
                ["4999.00", "17998.00", "299.00"],
                False,
                "交易金额",
            ),
        ],
    },
    "supplier_info": {
        "comment": "供应商信息表",
        "fields": [
            (
                "supplier_id",
                "VARCHAR(32)",
                "供应商编号",
                ["S001", "S002", "S003"],
                True,
                "供应商编号",
            ),
            (
                "supplier_name",
                "VARCHAR(200)",
                "供应商名称",
                ["华为技术有限公司", "联想集团", "小米科技"],
                False,
                "供应商名称",
            ),
            (
                "contact",
                "VARCHAR(50)",
                "联系人",
                ["赵六", "钱七", "孙八"],
                False,
                "其他",
            ),
            (
                "contact_phone",
                "VARCHAR(20)",
                "联系电话",
                ["0755-88888888", "010-66666666"],
                False,
                "联系电话",
            ),
            (
                "cooperation_date",
                "DATE",
                "合作起始日期",
                ["2020-01-01", "2021-06-01", "2022-03-15"],
                False,
                "订单日期",
            ),
        ],
    },
}

# 医疗场景字段模板
MEDICAL_TABLES = {
    "patient_info": {
        "comment": "患者基本信息表",
        "fields": [
            (
                "patient_id",
                "VARCHAR(32)",
                "患者编号",
                ["PAT001", "PAT002", "PAT003"],
                True,
                "客户编号",
            ),
            (
                "patient_name",
                "VARCHAR(100)",
                "患者姓名",
                ["张医生", "李患者", "王患者"],
                False,
                "客户姓名",
            ),
            (
                "id_card_no",
                "VARCHAR(18)",
                "身份证号",
                ["110101199001011234", "320102198506157890"],
                False,
                "身份证号",
            ),
            (
                "phone_no",
                "VARCHAR(20)",
                "手机号码",
                ["13800138000", "13912345678"],
                False,
                "联系电话",
            ),
            ("gender_code", "CHAR(1)", "性别编码", ["1", "2", "1"], False, "性别"),
            (
                "birthday",
                "DATE",
                "出生日期",
                ["1990-01-01", "1985-06-15", "1975-12-30"],
                False,
                "出生日期",
            ),
            ("blood_type", "VARCHAR(5)", "血型", ["A", "B", "O", "AB"], False, "其他"),
            (
                "address_full",
                "VARCHAR(500)",
                "家庭住址",
                ["北京市朝阳区...", "上海市浦东新区..."],
                False,
                "客户地址",
            ),
            (
                "emergency_contact",
                "VARCHAR(50)",
                "紧急联系人",
                ["李某", "王某"],
                False,
                "其他",
            ),
        ],
    },
    "diagnosis_record": {
        "comment": "诊断记录表",
        "fields": [
            (
                "diag_id",
                "VARCHAR(32)",
                "诊断编号",
                ["D202301001", "D202301002"],
                True,
                "交易流水号",
            ),
            (
                "patient_id",
                "VARCHAR(32)",
                "患者编号",
                ["PAT001", "PAT002"],
                False,
                "客户编号",
            ),
            (
                "doctor_id",
                "VARCHAR(32)",
                "医生编号",
                ["DOC001", "DOC002"],
                False,
                "员工编号",
            ),
            (
                "diagnosis_code",
                "VARCHAR(20)",
                "诊断编码(ICD)",
                ["J00", "I10", "E11"],
                False,
                "产品编号",
            ),
            (
                "diagnosis_desc",
                "VARCHAR(500)",
                "诊断描述",
                ["急性鼻咽炎", "原发性高血压", "2型糖尿病"],
                False,
                "其他",
            ),
            (
                "diag_date",
                "DATE",
                "诊断日期",
                ["2023-01-15", "2023-02-20", "2023-03-10"],
                False,
                "订单日期",
            ),
            (
                "department",
                "VARCHAR(50)",
                "科室",
                ["呼吸内科", "心血管内科", "内分泌科"],
                False,
                "部门名称",
            ),
        ],
    },
    "prescription": {
        "comment": "处方表",
        "fields": [
            (
                "pres_id",
                "VARCHAR(32)",
                "处方编号",
                ["PRE001", "PRE002", "PRE003"],
                True,
                "合同编号",
            ),
            (
                "patient_id",
                "VARCHAR(32)",
                "患者编号",
                ["PAT001", "PAT002"],
                False,
                "客户编号",
            ),
            (
                "doctor_id",
                "VARCHAR(32)",
                "医生编号",
                ["DOC001", "DOC002"],
                False,
                "员工编号",
            ),
            (
                "drug_name",
                "VARCHAR(200)",
                "药品名称",
                ["阿莫西林胶囊", "硝苯地平片", "二甲双胍片"],
                False,
                "产品名称",
            ),
            (
                "dosage",
                "VARCHAR(50)",
                "用法用量",
                ["0.5g tid", "10mg qd", "0.5g tid"],
                False,
                "其他",
            ),
            (
                "total_cost",
                "DECIMAL(10,2)",
                "总费用",
                ["128.50", "256.00", "89.90"],
                False,
                "交易金额",
            ),
            (
                "pres_date",
                "DATE",
                "开方日期",
                ["2023-01-15", "2023-02-20", "2023-03-10"],
                False,
                "合同日期",
            ),
            (
                "pharmacy_remark",
                "VARCHAR(500)",
                "药房备注",
                ["已发药", "缺药未发", "已发药"],
                False,
                "其他",
            ),
        ],
    },
    "employee_info": {
        "comment": "员工信息表",
        "fields": [
            (
                "emp_id",
                "VARCHAR(32)",
                "员工编号",
                ["DOC001", "DOC002", "NUR001"],
                True,
                "员工编号",
            ),
            (
                "emp_name",
                "VARCHAR(100)",
                "员工姓名",
                ["赵医生", "钱医生", "孙护士"],
                False,
                "客户姓名",
            ),
            (
                "dept_name",
                "VARCHAR(50)",
                "部门名称",
                ["呼吸内科", "心血管内科", "护理部"],
                False,
                "部门名称",
            ),
            (
                "position",
                "VARCHAR(50)",
                "岗位名称",
                ["主任医师", "主治医师", "护士长"],
                False,
                "岗位名称",
            ),
            (
                "hire_date",
                "DATE",
                "入职日期",
                ["2010-03-01", "2015-07-15", "2012-01-01"],
                False,
                "入职日期",
            ),
            (
                "emp_email",
                "VARCHAR(100)",
                "邮箱",
                ["zhao@hospital.com", "qian@hospital.com"],
                False,
                "邮箱地址",
            ),
        ],
    },
}

# 场景字典
SCENARIO_TABLES = {
    "finance": FINANCE_TABLES,
    "ecommerce": ECOMMERCE_TABLES,
    "medical": MEDICAL_TABLES,
}

# 字段名到业务语义标签的映射 (用于确定 ground truth)
FIELD_TO_SEM_LABEL = {
    # 客户/人员相关
    "cust_name": "客户姓名",
    "patient_name": "客户姓名",
    "emp_name": "客户姓名",
    "cust_id": "客户编号",
    "patient_id": "客户编号",
    "emp_id": "员工编号",
    "doctor_id": "员工编号",
    "id_card": "身份证号",
    "id_card_no": "身份证号",
    "phone": "联系电话",
    "phone_no": "联系电话",
    "contact_phone": "联系电话",
    "shipping_phone": "联系电话",
    "email": "邮箱地址",
    "emp_email": "邮箱地址",
    "address": "客户地址",
    "address_full": "客户地址",
    "shipping_addr": "客户地址",
    "gender": "性别",
    "gender_code": "性别",
    "birth_date": "出生日期",
    "birthday": "出生日期",
    "birth": "出生日期",
    # 订单相关
    "order_id": "订单编号",
    "order_date": "订单日期",
    "diag_date": "订单日期",
    "pres_date": "合同日期",
    "open_date": "订单日期",
    "cooperation_date": "订单日期",
    "start_date": "合同日期",
    "end_date": "合同日期",
    "hire_date": "入职日期",
    "order_status": "订单状态",
    "status": "订单状态",
    "loan_status": "合同状态",
    "total_amount": "订单金额",
    "balance": "订单金额",
    "loan_amount": "合同金额",
    "total_cost": "交易金额",
    # 产品相关
    "prod_id": "产品编号",
    "prod_name": "产品名称",
    "category": "产品分类",
    "unit_price": "产品单价",
    "stock_qty": "库存数量",
    "quantity": "库存数量",
    # 交易相关
    "txn_id": "交易流水号",
    "diag_id": "交易流水号",
    "txn_amount": "交易金额",
    "subtotal": "交易金额",
    "txn_time": "交易时间",
    "txn_type": "操作类型",
    # 合同相关
    "loan_id": "合同编号",
    "pres_id": "合同编号",
    "supplier_id": "供应商编号",
    "supplier_name": "供应商名称",
    "counterparty": "供应商名称",
    # 部门/岗位
    "dept_name": "部门名称",
    "department": "部门名称",
    "position": "岗位名称",
    "detail_id": "订单编号",
    "cust_type": "其他",
    "acct_type": "其他",
    "currency": "其他",
    "collateral": "其他",
    # 治疗相关
    "drug_name": "产品名称",
    "diagnosis_desc": "其他",
    "diagnosis_code": "产品编号",
    "blood_type": "其他",
    "dosage": "其他",
    "remark": "其他",
    "pharmacy_remark": "其他",
    "emergency_contact": "其他",
    "contact": "其他",
    "acct_id": "客户编号",
    "interest_rate": "其他",
    "loan_term": "其他",
}

FIELD_TO_TECH_LABEL = {
    "VARCHAR": "STRING",
    "CHAR": "STRING",
    "TEXT": "STRING",
    "INT": "INTEGER",
    "INTEGER": "INTEGER",
    "BIGINT": "BIGINT",
    "SMALLINT": "INTEGER",
    "DECIMAL": "FLOAT",
    "NUMERIC": "FLOAT",
    "FLOAT": "FLOAT",
    "DOUBLE": "FLOAT",
    "REAL": "FLOAT",
    "DATE": "DATE",
    "DATETIME": "TIMESTAMP",
    "TIMESTAMP": "TIMESTAMP",
    "TIME": "TIMESTAMP",
    "BOOLEAN": "BOOLEAN",
    "BOOL": "BOOLEAN",
}

# 外键关系定义
FOREIGN_KEYS = {
    "finance": [
        ("account_info", "cust_id", "customer_info", "cust_id"),
        ("transaction_log", "acct_id", "account_info", "acct_id"),
        ("loan_info", "cust_id", "customer_info", "cust_id"),
    ],
    "ecommerce": [
        ("order_info", "cust_id", "customer_info", "cust_id"),
        ("order_detail", "order_id", "order_info", "order_id"),
        ("order_detail", "prod_id", "product_info", "prod_id"),
        ("product_info", "supplier_id", "supplier_info", "supplier_id"),
    ],
    "medical": [
        ("diagnosis_record", "patient_id", "patient_info", "patient_id"),
        ("diagnosis_record", "doctor_id", "employee_info", "emp_id"),
        ("prescription", "patient_id", "patient_info", "patient_id"),
        ("prescription", "doctor_id", "employee_info", "emp_id"),
    ],
}


def get_sem_label(field_name: str) -> str:
    """根据字段名推断业务语义标签 (Ground Truth)"""
    # 先尝试精确匹配
    if field_name in FIELD_TO_SEM_LABEL:
        return FIELD_TO_SEM_LABEL[field_name]
    # 尝试部分匹配
    for key, label in FIELD_TO_SEM_LABEL.items():
        if key in field_name:
            return label
    return "其他"


def get_tech_label(raw_type: str) -> str:
    """根据原始数据类型推断技术标签 (Ground Truth)"""
    for type_prefix, label in FIELD_TO_TECH_LABEL.items():
        if raw_type.upper().startswith(type_prefix):
            return label
    return "STRING"


# ============================================================
# 合成数据集生成器
# ============================================================


class SyntheticDatasetGenerator:
    """
    合成数据集生成器
    根据预定义的业务场景模板生成模拟元数据
    """

    def __init__(self, seed: int = 42):
        self.random = random.Random(seed)
        self.np_random = np.random.RandomState(seed)
        self.label_encoder = LabelEncoder()

    def generate_scenario(self, scenario: str) -> List[MetaEntity]:
        """
        生成单个场景的数据集

        Args:
            scenario: 场景名称 ("finance", "ecommerce", "medical")

        Returns:
            List[MetaEntity]: 生成的元实体列表
        """
        tables_schema = SCENARIO_TABLES.get(scenario)
        if tables_schema is None:
            raise ValueError(f"Unknown scenario: {scenario}")

        entities = []
        for table_name, table_def in tables_schema.items():
            for field_def in table_def["fields"]:
                field_name, raw_type, comment, samples = field_def[:4]
                is_pk = field_def[4] if len(field_def) > 4 else False

                # 确定真实标签
                true_tech = get_tech_label(raw_type)
                true_sem = get_sem_label(field_name)

                # 构造 FieldMeta
                field_meta = FieldMeta(
                    table_name=table_name,
                    field_name=field_name,
                    data_type=raw_type,
                    comment=comment,
                    sample_values=samples,
                    is_primary_key=is_pk,
                    total_count=10000,
                    null_count=self.random.randint(0, 100),
                    distinct_count=self.random.randint(10, 5000),
                )

                # 构造 MetaEntity
                entity = MetaEntity(
                    table_name=table_name,
                    field_name=field_name,
                    field_meta=field_meta,
                    raw_type=raw_type,
                    true_tech_label=true_tech,
                    true_sem_label=true_sem,
                )
                entities.append(entity)

        return entities

    def generate_all(self) -> Dict[str, List[MetaEntity]]:
        """
        生成所有场景的数据集

        Returns:
            Dict: {scenario: [MetaEntity, ...]}
        """
        all_data = {}
        for scenario in cfg.data.scenarios:
            entities = self.generate_scenario(scenario)
            all_data[scenario] = entities
        return all_data

    @staticmethod
    def build_graph_edges(
        scenario: str, entities: List[MetaEntity]
    ) -> List[Tuple[int, int, str]]:
        """
        构建图结构边 (外键关系)
        用于 GNN 的结构特征提取

        Returns:
            List[Tuple[int, int, str]]: (source_idx, target_idx, relation_type)
        """
        # 构建表名->字段索引的映射
        table_field_indices = defaultdict(list)
        for idx, ent in enumerate(entities):
            table_field_indices[ent.table_name].append((idx, ent.field_name))

        # 构建字段名->索引的映射 (表内)
        field_idx_in_table = defaultdict(dict)
        for idx, ent in enumerate(entities):
            field_idx_in_table[ent.table_name][ent.field_name] = idx

        edges = []
        fkeys = FOREIGN_KEYS.get(scenario, [])

        for src_table, src_field, dst_table, dst_field in fkeys:
            src_idx = field_idx_in_table.get(src_table, {}).get(src_field)
            dst_idx = field_idx_in_table.get(dst_table, {}).get(dst_field)
            if src_idx is not None and dst_idx is not None:
                edges.append((src_idx, dst_idx, "foreign_key"))
                edges.append((dst_idx, src_idx, "foreign_key"))  # 双向边

        return edges


# ============================================================
# 数据集加载器
# ============================================================


class MetaEntityDataset(torch.utils.data.Dataset):
    """MetaEntity 数据集包装器，用于模型训练"""

    def __init__(self, entities: List[MetaEntity]):
        self.entities = entities
        self.label_encoder = LabelEncoder()

    def __len__(self):
        return len(self.entities)

    def __getitem__(self, idx):
        ent = self.entities[idx]
        # 文本输入
        text = ent.text_input
        # 标签
        tech_label = self.label_encoder.encode_tech(ent.true_tech_label)
        sem_label = self.label_encoder.encode_sem(ent.true_sem_label)

        return {
            "text": text,
            "tech_label": tech_label,
            "sem_label": sem_label,
            "index": idx,
        }


def split_dataset(
    entities: List[MetaEntity],
    ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> Tuple[List[MetaEntity], List[MetaEntity], List[MetaEntity]]:
    """分割数据集为训练/验证/测试"""
    random.seed(seed)
    indices = list(range(len(entities)))
    random.shuffle(indices)

    n = len(entities)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    train = [entities[i] for i in train_idx]
    val = [entities[i] for i in val_idx]
    test = [entities[i] for i in test_idx]

    return train, val, test


def get_few_shot_subset(
    entities: List[MetaEntity], n_samples: int = 50, seed: int = 42
) -> List[MetaEntity]:
    """获取少样本子集"""
    random.seed(seed)
    indices = list(range(len(entities)))
    random.shuffle(indices)
    selected = [entities[i] for i in indices[: min(n_samples, len(entities))]]
    return selected

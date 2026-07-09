"""
真实数据集导入器
将下载的真实数据集转换为实验可用的 MetaEntity 格式
"""

import csv
import json
import os
import random
import re
import sqlite3
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import config.config as cfg_mod
from config.config import cfg
from data.preprocessing import FieldMeta, LabelEncoder, MetaEntity


class RealDatasetImporter:
    """
    真实数据集导入器
    支持: Chinook, Northwind, Pubs, 开放数据等
    """

    def __init__(self, seed: int = 42):
        self.random = random.Random(seed)
        self.label_encoder = LabelEncoder()
        self.data_dir = os.path.join(cfg_mod.PROJECT_ROOT, "data", "selfgen")

    # ============================================================
    # 1. Chinook 数据库导入
    # ============================================================
    def import_chinook(self, db_path: str = None) -> List[MetaEntity]:
        """
        导入 Chinook 数据库
        SQLite 格式，13 表，69 字段
        """
        if db_path is None:
            db_path = os.path.join(self.data_dir, "chinook.db")
            # 尝试备用路径
            alt_path = "/tmp/chinook_data/chinook.db"
            if os.path.exists(alt_path):
                db_path = alt_path

        if not os.path.exists(db_path):
            print(f"  [Chinook] 数据库未找到: {db_path}")
            return []

        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
        tables = [r[0] for r in cursor.fetchall() if not r[0].startswith("sqlite_")]

        entities = []
        for table in tables:
            cursor.execute(f'PRAGMA table_info("{table}")')
            columns = cursor.fetchall()
            cursor.execute(f'SELECT COUNT(*) FROM "{table}"')
            row_count = cursor.fetchone()[0]
            cursor.execute(f'SELECT * FROM "{table}" LIMIT 5')
            sample_rows = cursor.fetchall()

            for i, col in enumerate(columns):
                cid, name, dtype, notnull, default_val, pk = col
                sample_vals = []
                for row in sample_rows:
                    if i < len(row) and row[i] is not None:
                        sample_vals.append(str(row[i]))

                field_meta = FieldMeta(
                    table_name=table,
                    field_name=name,
                    data_type=dtype,
                    comment="",
                    sample_values=sample_vals[:5],
                    is_primary_key=bool(pk),
                    total_count=row_count,
                    null_count=0,
                    distinct_count=min(100, row_count),
                )

                true_tech = self._infer_tech_label(name, dtype)
                true_sem = self._infer_sem_label_auto(name, table)

                entity = MetaEntity(
                    table_name=table,
                    field_name=name,
                    field_meta=field_meta,
                    raw_type=dtype,
                    true_tech_label=true_tech,
                    true_sem_label=true_sem,
                )
                entities.append(entity)

        conn.close()
        print(f"  [Chinook] {len(entities)} 字段, {len(tables)} 表")
        return entities

    # ============================================================
    # 2. Northwind 数据库导入 (从SQL DDL)
    # ============================================================
    def import_northwind(self) -> List[MetaEntity]:
        """导入 Northwind 数据库 (从下载的 schema JSON)"""
        schema_path = os.path.join(self.data_dir, "northwind_schema.json")
        if not os.path.exists(schema_path):
            print(f"  [Northwind] 未找到: {schema_path}")
            return []

        with open(schema_path, "r", encoding="utf-8") as f:
            tables = json.load(f)

        entities = []
        for table_name, info in tables.items():
            for col in info.get("columns", []):
                field_meta = FieldMeta(
                    table_name=table_name,
                    field_name=col["name"],
                    data_type=col["type"],
                    comment="",
                    sample_values=[],
                    is_primary_key=col.get("is_pk", False),
                    total_count=1000,
                    null_count=0 if not col.get("nullable", True) else 100,
                    distinct_count=50,
                )
                true_tech = self._infer_tech_label(col["name"], col["type"])
                true_sem = self._infer_sem_label_auto(col["name"], table_name)
                entity = MetaEntity(
                    table_name=table_name,
                    field_name=col["name"],
                    field_meta=field_meta,
                    raw_type=col["type"],
                    true_tech_label=true_tech,
                    true_sem_label=true_sem,
                )
                entities.append(entity)

        print(f"  [Northwind] {len(entities)} 字段, {len(tables)} 表")
        return entities

    # ============================================================
    # 3. 从CSV文件导入 (开放数据)
    # ============================================================
    def import_from_csv(self, filepath: str, source_name: str) -> List[MetaEntity]:
        """
        从 CSV 文件导入 (取前100行分析 Schema)
        适用于开放数据平台的 CSV 导出
        """
        if not os.path.exists(filepath):
            print(f"  [{source_name}] 未找到: {filepath}")
            return []

        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                return []

            # 读样例行
            sample_rows = []
            for i, row in enumerate(reader):
                if i >= 100:
                    break
                sample_rows.append(row)

        entities = []
        for i, col_name in enumerate(header):
            # 收集样例值
            sample_vals = []
            for row in sample_rows:
                if i < len(row) and row[i] and row[i].strip():
                    sample_vals.append(row[i].strip())

            # 推断数据类型
            inferred_type = self._infer_type_from_samples(sample_vals)

            field_meta = FieldMeta(
                table_name=source_name,
                field_name=col_name,
                data_type=inferred_type,
                comment="",
                sample_values=sample_vals[:5],
                total_count=len(sample_rows),
                null_count=sum(1 for r in sample_rows if i >= len(r) or not r[i]),
                distinct_count=len(set(sample_vals)),
            )
            true_tech = self._infer_tech_label(col_name, inferred_type)
            true_sem = self._infer_sem_label_auto(col_name, source_name)
            entity = MetaEntity(
                table_name=source_name,
                field_name=col_name,
                field_meta=field_meta,
                raw_type=inferred_type,
                true_tech_label=true_tech,
                true_sem_label=true_sem,
            )
            entities.append(entity)

        print(f"  [{source_name}] {len(entities)} 字段, {len(sample_rows)} 行数据")
        return entities

    # ============================================================
    # 4. 批量导入所有可用数据集
    # ============================================================
    def import_all(self) -> Dict[str, List[MetaEntity]]:
        """导入所有可用的真实数据集"""
        print("=" * 50)
        print("  真实数据集导入")
        print("=" * 50)

        all_data = {}

        # 扫描 selfgen 目录
        if not os.path.exists(self.data_dir):
            print(f"  selfgen 目录不存在: {self.data_dir}")
            print("  请先运行: scripts/download_datasets.sh")
            return all_data

        # Chinook
        entities = self.import_chinook()
        if entities:
            all_data["chinook"] = entities

        # Northwind
        entities = self.import_northwind()
        if entities:
            all_data["northwind"] = entities

        # CSV 数据文件
        csv_files = [
            ("nyc_311", "nyc_311_columns.csv"),
            ("chicago", "chicago_columns.csv"),
            ("sf_open_data", "sf_columns.csv"),
        ]
        for name, fname in csv_files:
            fpath = os.path.join(self.data_dir, fname)
            if os.path.exists(fpath):
                entities = self.import_from_csv(fpath, name)
                if entities:
                    all_data[name] = entities

        return all_data

    # ============================================================
    # 辅助方法
    # ============================================================
    @staticmethod
    def _infer_tech_label(field_name: str, data_type: str) -> str:
        """推断技术标签"""
        dt_upper = data_type.upper()
        fn_lower = field_name.lower()

        if any(
            t in dt_upper
            for t in ["INT", "NUMERIC", "DECIMAL", "FLOAT", "DOUBLE", "REAL"]
        ):
            if any(t in dt_upper for t in ["BIGINT", "BIG"]):
                return "BIGINT"
            if "INT" in dt_upper:
                return "INTEGER"
            return "FLOAT"
        if any(t in dt_upper for t in ["DATE", "TIME"]):
            if "TIMESTAMP" in dt_upper or "DATETIME" in dt_upper:
                return "TIMESTAMP"
            return "DATE"
        if any(t in dt_upper for t in ["CHAR", "VARCHAR", "TEXT", "NVARCHAR", "NCHAR"]):
            return "STRING"
        if "BOOL" in dt_upper:
            return "BOOLEAN"
        if "BLOB" in dt_upper:
            return "STRING"

        # fallback 字段名推断
        if any(k in fn_lower for k in ["id", "count", "num", "qty"]):
            return "INTEGER"
        if any(
            k in fn_lower
            for k in ["price", "amount", "total", "rate", "cost", "salary"]
        ):
            return "FLOAT"
        if any(k in fn_lower for k in ["date", "time", "birth"]):
            return "DATE" if "date" in fn_lower or "birth" in fn_lower else "TIMESTAMP"
        if any(
            k in fn_lower for k in ["name", "desc", "address", "email", "phone", "code"]
        ):
            return "STRING"
        return "STRING"

    @staticmethod
    def _infer_type_from_samples(samples: List[str]) -> str:
        """从样例值推断数据类型"""
        if not samples:
            return "STRING"

        int_count = 0
        float_count = 0
        date_count = 0
        total = min(len(samples), 20)

        for s in samples[:total]:
            s = s.strip()
            if re.match(r"^\d{4}-\d{2}-\d{2}", s):
                date_count += 1
            elif re.match(r"^-?\d+$", s):
                int_count += 1
            elif re.match(r"^-?\d+\.?\d*$", s):
                float_count += 1

        if date_count > total * 0.5:
            return "DATE"
        if int_count > total * 0.5:
            return "INTEGER"
        if float_count + int_count > total * 0.5:
            return "FLOAT"
        return "VARCHAR(255)"

    @staticmethod
    def _infer_sem_label_auto(field_name: str, table_name: str = "") -> str:
        """
        基于命名规则自动推断业务语义标签
        使用与合成数据相同的标签体系
        """
        # 精确匹配规则: (字段名关键词, 完整表名关键词) -> 语义标签
        from config.config import cfg

        fn_lower = field_name.lower()
        tb_lower = table_name.lower()

        rules = [
            # 人员/客户相关
            (
                ["customerid", "customer_id", "custid", "cust_id", "clientid"],
                [],
                "客户编号",
            ),
            (
                ["employeeid", "employee_id", "empid", "emp_id", "staffid"],
                [],
                "员工编号",
            ),
            (["supplierid", "supplier_id"], [], "供应商编号"),
            (["customer", "client"], ["name"], "客户姓名"),
            (["employee"], ["name"], "客户姓名"),
            (["supplier"], ["name", "company"], "供应商名称"),
            (
                [
                    "firstname",
                    "first_name",
                    "lastname",
                    "last_name",
                    "fullname",
                    "full_name",
                ],
                [],
                "客户姓名",
            ),
            (["contactname", "contact_name"], [], "客户姓名"),
            (["companyname", "company_name"], [], "供应商名称"),
            (["address"], [], "客户地址"),
            (["phone", "tel", "mobile", "fax"], [], "联系电话"),
            (["email", "mail"], [], "邮箱地址"),
            (["city"], [], "其他"),
            (["region"], [], "其他"),
            (["country"], [], "其他"),
            (["postalcode", "postal_code", "zip", "zipcode"], [], "其他"),
            (["birth", "birthdate", "birth_date", "birthday"], [], "出生日期"),
            (["hiredate", "hire_date", "hire"], [], "入职日期"),
            (["title"], [], "岗位名称"),
            (["titleofcourtesy"], [], "其他"),
            (["reportsto", "reports_to"], [], "其他"),
            (["salary"], [], "其他"),
            (["gender", "sex"], [], "性别"),
            # 订单/交易相关
            (["orderid", "order_id", "ordid", "ord_id"], [], "订单编号"),
            (["orderdate", "order_date", "orddate"], [], "订单日期"),
            (["shippeddate", "shipped_date"], [], "订单日期"),
            (["requireddate", "required_date"], [], "订单日期"),
            (["freight"], [], "交易金额"),
            (["shipvia"], [], "其他"),
            (["shipname", "ship_name"], [], "其他"),
            (["shipaddress", "ship_address"], [], "客户地址"),
            (["shipcity", "ship_city"], [], "其他"),
            (["shipcountry", "ship_country"], [], "其他"),
            (["invoicedate", "invoice_date"], [], "订单日期"),
            (["invoiceduedate", "due_date"], [], "合同日期"),
            (["total", "totalamount", "total_amount"], [], "订单金额"),
            (["subtotal"], [], "交易金额"),
            (["unitprice", "unit_price", "price"], [], "产品单价"),
            (["quantity", "qty"], [], "库存数量"),
            (["discount"], [], "其他"),
            (["status"], [], "订单状态"),
            # 产品相关
            (["productid", "product_id", "prodid"], [], "产品编号"),
            (["productname", "product_name", "prodname"], [], "产品名称"),
            (["categoryid", "category_id"], [], "产品分类"),
            (["categoryname", "category_name"], [], "产品分类"),
            (["supplierid", "supplier_id"], [], "供应商编号"),
            (["unitsinstock", "stock"], [], "库存数量"),
            (["unitsonorder"], [], "库存数量"),
            (["reorderlevel"], [], "其他"),
            (["discontinued"], [], "其他"),
            # 发票/账单相关
            (["invoiceid", "invoice_id", "invid"], [], "交易流水号"),
            (["invoicelineid"], [], "订单编号"),
            (["trackid", "track_id"], [], "产品编号"),
            (["composer"], [], "其他"),
            (["milliseconds", "bytes", "unitprice"], [], "其他"),
            # 通用字段
            (["id"], [], "编号"),
            (["name"], [], "名称"),
            (["description", "desc"], [], "其他"),
            (["notes"], [], "其他"),
            (["date"], [], "日期"),
            (["time"], [], "时间"),
            (["code"], [], "编码"),
            (["type"], [], "其他"),
        ]

        for keywords, table_keys, label in rules:
            for kw in keywords:
                if kw in fn_lower:
                    # 检查表名条件
                    if table_keys:
                        for tk in table_keys:
                            if tk in tb_lower:
                                return label
                        continue
                    return label

        return "其他"

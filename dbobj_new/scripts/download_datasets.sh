#!/usr/bin/env bash
# ============================================================
# 真实数据集下载脚本
# 下载用于元对象识别实验的真实数据集
# ============================================================
set -e

CDIR="$(cd "$(dirname "$0")/.." && pwd)"
DATADIR="$CDIR/data/selfgen"

mkdir -p "$DATADIR"

echo "=========================================="
echo "  下载真实数据集"
echo "=========================================="

echo ""
echo "[1/6] Northwind DDL..."
curl -sfL --connect-timeout 10 \
  "https://raw.githubusercontent.com/Microsoft/sql-server-samples/master/samples/databases/northwind-pubs/instnwnd.sql" \
  -o "$DATADIR/northwind_ddl.sql" 2>/dev/null && echo "  OK" || echo "  FAIL"

echo "[2/6] Pubs DDL..."
curl -sfL --connect-timeout 10 \
  "https://raw.githubusercontent.com/Microsoft/sql-server-samples/master/samples/databases/northwind-pubs/instpubs.sql" \
  -o "$DATADIR/pubs_ddl.sql" 2>/dev/null && echo "  OK" || echo "  FAIL"

echo "[3/6] NYC Open Data (311 complaints)..."
curl -sfL --connect-timeout 10 \
  "https://data.cityofnewyork.us/api/views/erm2-nwe9/rows.csv?accessType=DOWNLOAD" \
  -o "$DATADIR/nyc_311_columns.csv" 2>/dev/null && echo "  OK" || echo "  FAIL"

echo "[4/6] Chicago Open Data..."
curl -sfL --connect-timeout 10 \
  "https://data.cityofchicago.org/api/views/xhc6-88s9/rows.csv?accessType=DOWNLOAD" \
  -o "$DATADIR/chicago_columns.csv" 2>/dev/null && echo "  OK" || echo "  FAIL"

echo "[5/6] SF Open Data..."
curl -sfL --connect-timeout 10 \
  "https://data.sfgov.org/api/views/vw6y-z8j6/rows.csv?accessType=DOWNLOAD" \
  -o "$DATADIR/sf_columns.csv" 2>/dev/null && echo "  OK" || echo "  FAIL"

echo "[6/6] US Government Data (data.gov)..."
# 直接从 data.gov 获取数据集清单
curl -sfL --connect-timeout 10 \
  "https://catalog.data.gov/api/3/action/package_list?limit=100" \
  -o "$DATADIR/datagov_packages.json" 2>/dev/null && echo "  OK" || echo "  FAIL"

echo ""
echo "=========================================="
echo "  下载完成"
echo "  数据保存至: $DATADIR"
echo "=========================================="

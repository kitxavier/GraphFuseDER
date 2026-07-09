#!/bin/bash
# ============================================================
# 实验运行脚本
# 用于运行元对象智能识别实验
# ============================================================

set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

# 创建必要的目录
mkdir -p output/figures output/results checkpoints

# 检查 Python
PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" &> /dev/null; then
    echo "错误: 未找到 $PYTHON"
    exit 1
fi

# 安装依赖
echo "=========================================="
echo "  安装依赖..."
echo "=========================================="
$PYTHON -m pip install -r requirements.txt -q 2>&1 | tail -5

echo ""
echo "=========================================="
echo "  开始实验"
echo "=========================================="

# 解析参数
SCENARIO="${1:-all}"
EPOCHS="${2:-20}"
ABLATION_EPOCHS="${3:-5}"
QUICK="${4:-false}"

CMD="$PYTHON main.py --scenario $SCENARIO --epochs $EPOCHS --ablation_epochs $ABLATION_EPOCHS"
if [ "$QUICK" = "true" ]; then
    CMD="$CMD --quick"
fi

echo "  执行: $CMD"
echo ""

# 运行实验
$CMD

echo ""
echo "=========================================="
echo "  实验完成"
echo "=========================================="
echo "  结果保存在: $PROJECT_DIR/output/results/"
echo "  模型保存在: $PROJECT_DIR/checkpoints/"

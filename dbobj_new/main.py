#!/usr/bin/env python3
"""
元对象智能识别实验程序入口

使用方法:
    python main.py [--scenario all] [--seed 42] [--epochs 20] [--ablation_epochs 5]

参数:
    --scenario: 场景 (all/finance/ecommerce/medical)
    --seed: 随机种子
    --epochs: 模型训练轮数
    --ablation_epochs: 消融实验训练轮数
    --quick: 快速模式 (减少轮数)
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

# 确保项目根目录在路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.config import cfg
from experiment.runner import ExperimentRunner


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="元对象智能识别实验程序 (CN 122333120 A)"
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="all",
        choices=["all", "finance", "ecommerce", "medical"],
        help="业务场景 (默认: all)",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子 (默认: 42)")
    parser.add_argument(
        "--epochs", type=int, default=20, help="模型训练轮数 (默认: 20)"
    )
    parser.add_argument(
        "--ablation_epochs", type=int, default=5, help="消融实验训练轮数 (默认: 5)"
    )
    parser.add_argument("--quick", action="store_true", help="快速模式: 减少训练轮数")
    return parser.parse_args()


def set_seed(seed: int):
    """设置全局随机种子"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    """主函数"""
    args = parse_args()

    # 设置随机种子
    set_seed(args.seed)

    # 快速模式覆盖
    if args.quick:
        args.epochs = min(args.epochs, 5)
        args.ablation_epochs = min(args.ablation_epochs, 3)
        print("[快速模式] 减少训练轮数")

    print("=" * 70)
    print("  元对象智能识别实验程序")
    print("=" * 70)
    print(f"\n  配置:")
    print(f"    场景: {args.scenario}")
    print(f"    随机种子: {args.seed}")
    print(f"    设备: {cfg.experiment.device}")
    print(f"    本文模型训练轮数: {args.epochs}")
    print(f"    消融实验训练轮数: {args.ablation_epochs}")
    print()

    # 初始化实验运行器
    runner = ExperimentRunner(scenario=args.scenario, seed=args.seed)

    # ============ 实验 1: 对比实验 (Baselines) ============
    print("\n" + "#" * 70)
    print("#  实验一: 对比实验 (Baselines)")
    print("#" * 70)
    baseline_results = runner.run_baselines()

    # ============ 实验 2: 本文模型 ============
    print("\n" + "#" * 70)
    print("#  实验二: 模型训练与评估")
    print("#" * 70)
    patent_result = runner.train_patent_model(num_epochs=args.epochs)

    # ============ 实验 3: 消融实验 ============
    print("\n" + "#" * 70)
    print("#  实验三: 消融实验 (Ablation Study)")
    print("#" * 70)
    ablation_results = runner.run_ablation(num_epochs=args.ablation_epochs)

    # ============ 结果汇总 ============
    print("\n" + "#" * 70)
    print("#  结果汇总")
    print("#" * 70)
    summary_df = runner.generate_report()
    runner.print_summary()

    # 保存详细结果
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    result_path = os.path.join(cfg.results_dir, f"experiment_summary_{timestamp}.csv")
    summary_df.to_csv(result_path, index=False)
    print(f"\n完整结果已保存至: {result_path}")

    print("\n" + "=" * 70)
    print("  实验完成!")
    print("=" * 70)


if __name__ == "__main__":
    main()

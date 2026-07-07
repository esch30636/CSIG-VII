#!/usr/bin/env python3
"""
CSIG-6 赛道一：基于AIGC的可控图像增强 — 主入口

使用 Diffusion 架构（DiffBIR v2）对4K图像进行可控增强。
两阶段处理：
  1. SwinIR 退化去除 → 低频恢复
  2. Stable Diffusion + ControlNet → 细节生成

用法:
    # 处理测试集所有图像
    python run.py --input_dir data/test --output_dir output_dir

    # 处理单张图像
    python run.py --input data/test/case1.png --output output_dir/case1.jpg

    # 自定义参数
    python run.py --input_dir data/test --output_dir output_dir \\
        --tile_size 384 --steps 30 --strength 0.25

    # 下载权重
    python run.py --download_weights
"""

import argparse
import logging
import os
import sys

import yaml

# 添加项目根目录到 Python 路径
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.utils import setup_logging, ensure_output_dir
from src.pipeline import create_pipeline, EnhancementPipeline
from src.model_loader import download_weights

logger = logging.getLogger("run")


# ---------------------------------------------------------------------------
# 默认配置路径
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "config", "config.yaml")


# ---------------------------------------------------------------------------
# 命令行参数
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CSIG-6: Diffusion-based Controllable Image Enhancement",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --input_dir data/test --output_dir output_dir
  python run.py --input data/test/case1.png --output output_dir/case1.jpg
  python run.py --download_weights
        """,
    )

    # 模式选择
    parser.add_argument(
        "--download_weights",
        action="store_true",
        help="下载预训练权重后退出",
    )

    # 输入输出
    parser.add_argument(
        "--input",
        type=str,
        help="单张输入图像路径",
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        help="输入图像目录（批量处理）",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="单张输出路径",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output_dir",
        help="批量输出目录（默认: output_dir）",
    )

    # 模型参数
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help="DDIM 采样步数（默认: 50，越大质量越好但越慢）",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=0.3,
        help="增强强度 (0~1, 默认: 0.3，越小越接近原图)",
    )
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=1.0,
        help="CFG 引导尺度（默认: 1.0）",
    )

    # 分块参数
    parser.add_argument(
        "--tile_size",
        type=int,
        default=512,
        help="分块大小（默认: 512，显存不足时减小）",
    )
    parser.add_argument(
        "--tile_overlap",
        type=int,
        default=64,
        help="分块重叠像素（默认: 64）",
    )

    # 其他
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="推理设备（默认: cuda）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子（默认: 42，-1 为随机）",
    )
    parser.add_argument(
        "--no_stage1",
        action="store_true",
        help="跳过 Stage 1 (SwinIR) 退化去除",
    )
    parser.add_argument(
        "--no_color_correction",
        action="store_true",
        help="禁用色彩校正",
    )
    parser.add_argument(
        "--jpg_quality",
        type=int,
        default=95,
        help="JPEG 输出质量（默认: 95）",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=DEFAULT_CONFIG,
        help=f"配置文件路径（默认: {DEFAULT_CONFIG}）",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="详细日志输出",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # 日志
    setup_logging(logging.DEBUG if args.verbose else logging.INFO)

    logger.info("=" * 60)
    logger.info("CSIG-6 Channel 01: Diffusion-based Image Enhancement")
    logger.info("=" * 60)

    # 下载权重模式
    if args.download_weights:
        logger.info("Downloading pretrained weights...")
        weights_dir = os.path.join(PROJECT_ROOT, "weights")
        download_weights(weights_dir)
        logger.info("Weights download complete.")
        return

    # 加载配置
    config = {}
    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logger.info(f"Loaded config: {args.config}")
    else:
        logger.warning(f"Config not found: {args.config}, using defaults")

    # 命令行参数覆盖配置
    if args.tile_size:
        config.setdefault("tiling", {})["tile_size"] = args.tile_size
        config["tiling"]["tile_overlap"] = args.tile_overlap

    if args.seed != 42:
        config.setdefault("inference", {})["seed"] = args.seed

    config.setdefault("inference", {})["jpg_quality"] = args.jpg_quality

    # 创建流水线
    logger.info("Creating enhancement pipeline...")
    pipeline = create_pipeline(config, device=args.device)

    # 推理
    kwargs = {
        "num_inference_steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "strength": args.strength,
        "enable_stage1": not args.no_stage1,
        "enable_color_correction": not args.no_color_correction,
    }

    if args.input:
        # 单张模式
        output_path = args.output or os.path.join(
            args.output_dir,
            os.path.splitext(os.path.basename(args.input))[0] + ".jpg",
        )
        ensure_output_dir(os.path.dirname(output_path) or ".")
        pipeline.enhance_image(args.input, output_path, **kwargs)

    elif args.input_dir:
        # 批量模式
        pipeline.enhance_batch(args.input_dir, args.output_dir, **kwargs)

    else:
        logger.error("请指定 --input 或 --input_dir")
        sys.exit(1)

    logger.info("All done!")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
CSIG-6 赛道一：基于 AIGC 的可控图像增强 — 主编排器

本脚本是官方 DiffBIR v2.1 推理的封装编排器（subprocess）。
DiffBIR 无 Python 库 API，只提供 CLI（inference.py）；这里负责：
  1. 组装并调用 DiffBIR 的 inference.py（原生两阶段 + 4K 分块）
  2. 输入/输出目录映射（DiffBIR 要求 --input 为目录，输出 {stem}.png + prompt.csv）
  3. 后处理：{stem}.png -> output_dir/{stem}.jpg（赛题命名与格式要求）
  4. 分辨率断言（赛题要求处理前后分辨率不变，4K）

技术路线：DiffBIR v2.1 = SwinIR 退化去除(Stage1) + IRControlNet/SD2.1-zsnr 扩散增强(Stage2)。

用法：
    # 批量处理测试集
    python run.py --input_dir data/test --output_dir output_dir

    # 验证集调参
    python run.py --input_dir data/eval/lq --output_dir output_eval --steps 50 --cfg_scale 4

    # 单张
    python run.py --input data/eval/lq/case1.jpg --output output_smoke/case1.jpg --steps 20
"""

import argparse
import logging
import os
import shutil
import subprocess
import sys
import tempfile

import yaml

try:
    import cv2
except ImportError:
    cv2 = None

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "config", "config.yaml")
DEFAULT_DIFFBIR_ROOT = os.path.join(PROJECT_ROOT, "third_party", "DiffBIR")

logging.basicConfig(
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger("run")


# ---------------------------------------------------------------------------
# 参数
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CSIG-6: DiffBIR v2.1 可控图像增强编排器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # 输入输出
    p.add_argument("--input", type=str, help="单张输入图像路径")
    p.add_argument("--input_dir", type=str, help="输入目录（批量）")
    p.add_argument("--output", type=str, help="单张输出路径（.jpg）")
    p.add_argument("--output_dir", type=str, default="output_dir", help="批量输出目录")

    # DiffBIR 核心参数（可被 config 覆盖，命令行优先）
    p.add_argument("--version", type=str, default=None, choices=["v2", "v2.1"], help="DiffBIR 版本")
    p.add_argument("--task", type=str, default=None, help="任务类型（默认 sr）")
    p.add_argument("--upscale", type=int, default=None, help="放大倍数（赛题要求分辨率不变，默认 1）")
    p.add_argument("--sampler", type=str, default=None, help="采样器（默认 spaced）")
    p.add_argument("--steps", type=int, default=None, help="扩散步数")
    p.add_argument("--cfg_scale", type=float, default=None, help="CFG 引导尺度")
    p.add_argument("--precision", type=str, default=None, choices=["fp32", "fp16", "bf16"], help="精度")
    p.add_argument("--pos_prompt", type=str, default=None, help="正向提示词")
    p.add_argument("--neg_prompt", type=str, default=None, help="负向提示词")

    # 分块（4K 必需）
    p.add_argument("--cldm_tile_size", type=int, default=None)
    p.add_argument("--cldm_tile_stride", type=int, default=None)

    # 其他
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--jpg_quality", type=int, default=None, help="JPEG 质量（默认 95）")
    p.add_argument("--diffbir_root", type=str, default=DEFAULT_DIFFBIR_ROOT, help="DiffBIR 仓库路径")
    p.add_argument("--config", type=str, default=DEFAULT_CONFIG)
    p.add_argument("--python", type=str, default=sys.executable, help="运行 DiffBIR 的 python 解释器")
    p.add_argument("--dry_run", action="store_true", help="只打印命令不执行")
    return p.parse_args()


# ---------------------------------------------------------------------------
# 配置合并（命令行 > config > 内置默认）
# ---------------------------------------------------------------------------

BUILTIN_DEFAULTS = {
    "version": "v2.1",
    "task": "sr",
    "upscale": 1,
    "sampler": "spaced",
    "steps": 50,
    "cfg_scale": 4.0,
    "precision": "bf16",
    "pos_prompt": "",
    "neg_prompt": "low quality, blurry, low-resolution, noisy, unsharp, weird textures",
    "seed": 231,
    "jpg_quality": 95,
    "cleaner_tiled": True,
    "cleaner_tile_size": 256,
    "cleaner_tile_stride": 128,
    "vae_encoder_tiled": True,
    "vae_encoder_tile_size": 256,
    "vae_decoder_tiled": True,
    "vae_decoder_tile_size": 256,
    "cldm_tiled": True,
    "cldm_tile_size": 512,
    "cldm_tile_stride": 256,
}


def resolve_settings(args: argparse.Namespace) -> dict:
    """合并内置默认 -> config.yaml(diffbir 段) -> 命令行覆盖。"""
    s = dict(BUILTIN_DEFAULTS)

    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        db = cfg.get("diffbir", {})
        for k, v in db.items():
            if v is not None:
                s[k] = v
        logger.info(f"已加载配置: {args.config}")

    # 命令行覆盖（仅当显式提供）
    cli = {
        "version": args.version, "task": args.task, "upscale": args.upscale,
        "sampler": args.sampler, "steps": args.steps, "cfg_scale": args.cfg_scale,
        "precision": args.precision, "pos_prompt": args.pos_prompt,
        "neg_prompt": args.neg_prompt, "seed": args.seed, "jpg_quality": args.jpg_quality,
        "cldm_tile_size": args.cldm_tile_size, "cldm_tile_stride": args.cldm_tile_stride,
    }
    for k, v in cli.items():
        if v is not None:
            s[k] = v
    return s


# ---------------------------------------------------------------------------
# 构建 DiffBIR 命令
# ---------------------------------------------------------------------------

def build_command(python: str, s: dict, in_dir: str, out_dir: str, device: str) -> list:
    cmd = [
        python, "-u", "inference.py",
        "--task", str(s["task"]),
        "--upscale", str(s["upscale"]),
        "--version", str(s["version"]),
        "--sampler", str(s["sampler"]),
        "--steps", str(s["steps"]),
        "--captioner", "none",                       # 不用 LLaVA（巨大且被墙）
        "--pos_prompt", str(s["pos_prompt"]),
        "--neg_prompt", str(s["neg_prompt"]),
        "--cfg_scale", str(s["cfg_scale"]),
        "--seed", str(s["seed"]),
        "--input", os.path.abspath(in_dir),
        "--output", os.path.abspath(out_dir),
        "--device", device,
        "--precision", str(s["precision"]),
    ]
    # 四组分块开关
    for prefix in ["cleaner", "vae_encoder", "vae_decoder", "cldm"]:
        if s.get(f"{prefix}_tiled"):
            cmd.append(f"--{prefix}_tiled")
            cmd += [f"--{prefix}_tile_size", str(s[f"{prefix}_tile_size"])]
            if f"{prefix}_tile_stride" in s:  # vae 无 stride
                cmd += [f"--{prefix}_tile_stride", str(s[f"{prefix}_tile_stride"])]
    return cmd


def check_weights(diffbir_root: str, version: str) -> None:
    """检查所需权重是否已就位，否则给出提示（DiffBIR 会尝试联网，但 HF 被墙会失败）。"""
    weights_dir = os.path.join(diffbir_root, "weights")
    needed = {
        "v2.1": ["realesrgan_s4_swinir_100k.pth", "sd2.1-base-zsnr-laionaes5.ckpt", "DiffBIR_v2.1.pt"],
        "v2": ["v2.pth"],
    }.get(version, [])
    missing = [f for f in needed if not os.path.exists(os.path.join(weights_dir, f))]
    if missing:
        logger.warning(
            f"缺少权重 {missing}（{weights_dir}）。DiffBIR 将尝试联网下载，"
            f"若 HF 被墙会失败。建议先运行:\n"
            f"    python scripts/download_weights_mirror.py --version {version}"
        )


# ---------------------------------------------------------------------------
# 后处理：png -> jpg，命名对齐，分辨率断言
# ---------------------------------------------------------------------------

def postprocess(raw_dir: str, in_dir: str, out_dir: str, jpg_quality: int) -> int:
    """将 DiffBIR 的 {stem}.png 转为 out_dir/{stem}.jpg，跳过 prompt.csv，校验分辨率。"""
    if cv2 is None:
        logger.error("未安装 opencv(cv2)，无法后处理。请在 DiffBIR 环境内运行。")
        return 0
    os.makedirs(out_dir, exist_ok=True)

    # 原始输入尺寸映射（用于分辨率断言）
    in_sizes = {}
    for fn in os.listdir(in_dir):
        stem, ext = os.path.splitext(fn)
        if ext.lower() in (".png", ".jpg", ".jpeg"):
            img = cv2.imread(os.path.join(in_dir, fn))
            if img is not None:
                in_sizes[stem] = (img.shape[1], img.shape[0])  # (w, h)

    count = 0
    for fn in sorted(os.listdir(raw_dir)):
        stem, ext = os.path.splitext(fn)
        if ext.lower() != ".png":
            continue  # 跳过 prompt.csv 等
        img = cv2.imread(os.path.join(raw_dir, fn))
        if img is None:
            logger.warning(f"无法读取输出 {fn}，跳过")
            continue

        # 分辨率断言：赛题要求处理前后分辨率不变
        if stem in in_sizes:
            in_w, in_h = in_sizes[stem]
            out_h, out_w = img.shape[:2]
            if (out_w, out_h) != (in_w, in_h):
                logger.warning(
                    f"{stem}: 输出 {out_w}x{out_h} != 输入 {in_w}x{in_h}，resize 回原尺寸"
                )
                img = cv2.resize(img, (in_w, in_h), interpolation=cv2.INTER_LANCZOS4)

        dst = os.path.join(out_dir, f"{stem}.jpg")
        cv2.imwrite(dst, img, [cv2.IMWRITE_JPEG_QUALITY, jpg_quality])
        count += 1
    logger.info(f"后处理完成: {count} 张 -> {out_dir}")
    return count


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def run_batch(python: str, s: dict, in_dir: str, out_dir: str, device: str,
              diffbir_root: str, dry_run: bool) -> None:
    check_weights(diffbir_root, s["version"])

    # DiffBIR 原始输出到临时目录，再后处理为 jpg
    raw_dir = tempfile.mkdtemp(prefix="diffbir_raw_")
    try:
        cmd = build_command(python, s, in_dir, raw_dir, device)
        logger.info("DiffBIR 命令:\n  " + " ".join(cmd))
        logger.info(f"  (cwd={diffbir_root})")

        if dry_run:
            logger.info("dry_run: 不执行。")
            return

        env = dict(os.environ)
        env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")  # 兜底：万一走 hf_hub API
        # [显存优化] 让 PyTorch 用可扩展显存段，减少碎片导致的“明明够却分配失败”。
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        ret = subprocess.run(cmd, cwd=diffbir_root, env=env)
        if ret.returncode != 0:
            logger.error(f"DiffBIR 推理失败，退出码 {ret.returncode}")
            sys.exit(ret.returncode)

        postprocess(raw_dir, in_dir, out_dir, s["jpg_quality"])
    finally:
        shutil.rmtree(raw_dir, ignore_errors=True)


def main():
    args = parse_args()
    s = resolve_settings(args)

    logger.info("=" * 56)
    logger.info(f"DiffBIR {s['version']} | task={s['task']} upscale={s['upscale']} "
                f"steps={s['steps']} cfg={s['cfg_scale']} precision={s['precision']}")
    logger.info("=" * 56)

    if not os.path.isdir(args.diffbir_root):
        logger.error(f"未找到 DiffBIR 仓库: {args.diffbir_root}\n"
                     f"请先: git clone https://github.com/XPixelGroup/DiffBIR {args.diffbir_root}")
        sys.exit(1)

    if args.input:
        # 单张：包一层临时输入目录
        tmp_in = tempfile.mkdtemp(prefix="diffbir_in_")
        try:
            base = os.path.basename(args.input)
            shutil.copy(args.input, os.path.join(tmp_in, base))
            stem = os.path.splitext(base)[0]
            out_path = args.output or os.path.join(args.output_dir, f"{stem}.jpg")
            out_dir = os.path.dirname(out_path) or "."
            run_batch(args.python, s, tmp_in, out_dir, args.device, args.diffbir_root, args.dry_run)
            # 若指定了具体 --output 且与 {stem}.jpg 不同名，重命名
            produced = os.path.join(out_dir, f"{stem}.jpg")
            if os.path.abspath(produced) != os.path.abspath(out_path) and os.path.exists(produced):
                os.replace(produced, out_path)
                logger.info(f"输出 -> {out_path}")
        finally:
            shutil.rmtree(tmp_in, ignore_errors=True)

    elif args.input_dir:
        run_batch(args.python, s, args.input_dir, args.output_dir, args.device,
                  args.diffbir_root, args.dry_run)
    else:
        logger.error("请指定 --input 或 --input_dir")
        sys.exit(1)

    logger.info("All done!")


if __name__ == "__main__":
    main()

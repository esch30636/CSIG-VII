#!/usr/bin/env python3
"""
CSIG-6 赛道一：验证集评估脚本

在验证集（data/eval）上计算有参考指标，用于本地调参对比。
赛题综合得分包含有参考 + 无参考指标，此处实现最常用的有参考指标：

  - PSNR  (越高越好)  峰值信噪比
  - SSIM  (越高越好)  结构相似度
  - LPIPS (越低越好)  感知相似度（AlexNet 特征）

用法:
    # 先用 run.py 处理验证集 lq，再评估输出 vs gt
    python evaluate.py --pred_dir output_eval --gt_dir data/eval/gt

    # 指定设备（LPIPS 用）
    python evaluate.py --pred_dir output_eval --gt_dir data/eval/gt --device cuda

    # 导出逐图结果到 CSV
    python evaluate.py --pred_dir output_eval --gt_dir data/eval/gt --csv result.csv
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("evaluate")


# ---------------------------------------------------------------------------
# 指标实现
# ---------------------------------------------------------------------------

def calculate_psnr(img1: np.ndarray, img2: np.ndarray, max_val: float = 255.0) -> float:
    """PSNR (dB)。输入为 uint8/float HWC，范围 [0,255]。"""
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    mse = np.mean((img1 - img2) ** 2)
    if mse <= 1e-10:
        return float("inf")
    return 20.0 * np.log10(max_val / np.sqrt(mse))


def _ssim_single_channel(img1: np.ndarray, img2: np.ndarray) -> float:
    """单通道 SSIM（高斯窗口，Wang et al. 2004 标准实现）。"""
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2

    sigma1_sq = cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    return float(ssim_map.mean())


def calculate_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """彩色 SSIM（三通道均值）。输入 HWC uint8 [0,255]。"""
    if img1.ndim == 2:
        return _ssim_single_channel(img1, img2)
    ssims = [_ssim_single_channel(img1[:, :, c], img2[:, :, c]) for c in range(img1.shape[2])]
    return float(np.mean(ssims))


class LPIPSMetric:
    """LPIPS 感知指标包装（懒加载，避免无 GPU/无包时崩溃）。"""

    def __init__(self, device: str = "cuda", net: str = "alex"):
        self.device = device
        self.net = net
        self.model = None
        self.available = False
        self._torch = None

    def load(self) -> bool:
        try:
            import torch
            import lpips

            self._torch = torch
            self.model = lpips.LPIPS(net=self.net, verbose=False).to(self.device)
            self.model.eval()
            self.available = True
            logger.info(f"LPIPS ({self.net}) loaded on {self.device}")
        except Exception as e:
            logger.warning(f"LPIPS unavailable, skipping: {e}")
            self.available = False
        return self.available

    def __call__(self, img1: np.ndarray, img2: np.ndarray) -> Optional[float]:
        """img HWC uint8 RGB [0,255] -> LPIPS 距离。"""
        if not self.available:
            return None
        torch = self._torch

        def to_tensor(img):
            t = torch.from_numpy(img.astype(np.float32) / 127.5 - 1.0)
            return t.permute(2, 0, 1).unsqueeze(0).to(self.device)

        with torch.no_grad():
            d = self.model(to_tensor(img1), to_tensor(img2))
        return float(d.item())


# ---------------------------------------------------------------------------
# IO / 配对
# ---------------------------------------------------------------------------

def _read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _match_pairs(pred_dir: str, gt_dir: str) -> List[Tuple[str, str, str]]:
    """按文件名 stem 配对 pred 与 gt。返回 (name, pred_path, gt_path)。"""
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}

    def index(d):
        return {
            p.stem: str(p)
            for p in Path(d).iterdir()
            if p.suffix.lower() in exts
        }

    pred_idx = index(pred_dir)
    gt_idx = index(gt_dir)

    common = sorted(set(pred_idx) & set(gt_idx), key=lambda s: (len(s), s))
    missing_pred = sorted(set(gt_idx) - set(pred_idx))
    if missing_pred:
        logger.warning(f"{len(missing_pred)} gt 图无对应预测: {missing_pred}")
    if not common:
        raise RuntimeError("pred_dir 与 gt_dir 没有同名文件，无法评估")

    return [(n, pred_idx[n], gt_idx[n]) for n in common]


# ---------------------------------------------------------------------------
# 主评估
# ---------------------------------------------------------------------------

def evaluate(
    pred_dir: str,
    gt_dir: str,
    device: str = "cuda",
    csv_path: Optional[str] = None,
) -> Dict[str, float]:
    pairs = _match_pairs(pred_dir, gt_dir)
    logger.info(f"评估 {len(pairs)} 组配对图像")

    lpips_metric = LPIPSMetric(device=device)
    lpips_metric.load()

    rows = []
    for name, pred_path, gt_path in pairs:
        pred = _read_rgb(pred_path)
        gt = _read_rgb(gt_path)

        # 尺寸不一致时将 pred 对齐到 gt（赛题要求分辨率不变，正常应一致）
        if pred.shape != gt.shape:
            logger.warning(
                f"{name}: 尺寸不一致 pred={pred.shape} gt={gt.shape}, resize pred->gt"
            )
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LANCZOS4)

        psnr = calculate_psnr(pred, gt)
        ssim = calculate_ssim(pred, gt)
        lp = lpips_metric(pred, gt)

        rows.append({"name": name, "psnr": psnr, "ssim": ssim, "lpips": lp})
        lp_str = f"{lp:.4f}" if lp is not None else "N/A"
        logger.info(f"  {name:12s} | PSNR {psnr:7.3f} | SSIM {ssim:.4f} | LPIPS {lp_str}")

    # 汇总（忽略 PSNR=inf 的完美匹配）
    psnrs = [r["psnr"] for r in rows if np.isfinite(r["psnr"])]
    ssims = [r["ssim"] for r in rows]
    lpips_vals = [r["lpips"] for r in rows if r["lpips"] is not None]

    summary = {
        "count": len(rows),
        "psnr": float(np.mean(psnrs)) if psnrs else float("nan"),
        "ssim": float(np.mean(ssims)) if ssims else float("nan"),
        "lpips": float(np.mean(lpips_vals)) if lpips_vals else float("nan"),
    }

    logger.info("=" * 56)
    logger.info(
        f"平均  | PSNR {summary['psnr']:7.3f} | SSIM {summary['ssim']:.4f} | "
        f"LPIPS {summary['lpips']:.4f}  (n={summary['count']})"
    )
    logger.info("=" * 56)

    if csv_path:
        import csv
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["name", "psnr", "ssim", "lpips"])
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        logger.info(f"逐图结果已保存: {csv_path}")

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CSIG-6 验证集评估（PSNR / SSIM / LPIPS）"
    )
    parser.add_argument("--pred_dir", type=str, required=True, help="增强结果目录")
    parser.add_argument("--gt_dir", type=str, default="data/eval/gt", help="参考图目录")
    parser.add_argument("--device", type=str, default="cuda", help="LPIPS 计算设备")
    parser.add_argument("--csv", type=str, default=None, help="逐图结果 CSV 输出路径")
    return parser.parse_args()


def main():
    logging.basicConfig(
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        level=logging.INFO,
    )
    args = parse_args()

    if not os.path.isdir(args.pred_dir):
        logger.error(f"pred_dir 不存在: {args.pred_dir}")
        sys.exit(1)
    if not os.path.isdir(args.gt_dir):
        logger.error(f"gt_dir 不存在: {args.gt_dir}")
        sys.exit(1)

    evaluate(args.pred_dir, args.gt_dir, device=args.device, csv_path=args.csv)


if __name__ == "__main__":
    main()

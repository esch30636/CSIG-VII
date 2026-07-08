"""
[已废弃 DEPRECATED] 供旧 diffusers 骨架（src/pipeline.py 等）使用，已不在主流程中。
主流程见 run.py。evaluate.py 不依赖本模块。

工具函数模块：图像IO、色彩校正、边界处理等通用工具。
"""

import os
import logging
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 日志配置
# ---------------------------------------------------------------------------

def setup_logging(level: int = logging.INFO) -> None:
    """配置全局日志格式。"""
    logging.basicConfig(
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=level,
    )


# ---------------------------------------------------------------------------
# 图像IO（支持4K大图的高效读写）
# ---------------------------------------------------------------------------

def imread_uint(path: str, n_channels: int = 3) -> np.ndarray:
    """
    读取图像，返回 uint8 BGR (OpenCV) 格式。

    Args:
        path: 图像路径
        n_channels: 期望通道数（1 或 3）

    Returns:
        np.ndarray: HWC uint8 图像数组
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")

    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to decode image: {path}")

    # 灰度图转3通道
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    return img


def imread_tensor(
    path: str,
    device: str = "cuda",
    normalize: bool = True,
) -> torch.Tensor:
    """
    读取图像并转换为 Tensor（RGB, CxHxW, float32）。

    Args:
        path: 图像路径
        device: 目标设备
        normalize: 是否归一化到 [-1, 1]

    Returns:
        torch.Tensor: (1, 3, H, W) float32
    """
    img = imread_uint(path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(img_rgb).float().permute(2, 0, 1).unsqueeze(0)
    tensor = tensor.to(device)

    if normalize:
        tensor = tensor / 127.5 - 1.0  # [0,255] -> [-1,1]

    return tensor


def tensor_to_image(tensor: torch.Tensor, denormalize: bool = True) -> np.ndarray:
    """
    Tensor 转为 numpy uint8 RGB 图像。

    Args:
        tensor: (1, 3, H, W) 或 (3, H, W) float32
        denormalize: 是否从 [-1,1] 反归一化

    Returns:
        np.ndarray: HWC uint8 RGB
    """
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)

    img = tensor.detach().float().cpu()

    if denormalize:
        img = (img + 1.0) * 127.5  # [-1,1] -> [0,255]

    img = img.clamp(0, 255).permute(1, 2, 0).numpy().astype(np.uint8)
    return img


def imwrite(path: str, img: np.ndarray, jpg_quality: int = 95) -> None:
    """
    写入图像到磁盘。自动创建目录。

    Args:
        path: 输出路径
        img: HWC uint8 图像（RGB 或 BGR）
        jpg_quality: JPEG 质量（仅对 .jpg 有效）
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    if path.lower().endswith(".jpg") or path.lower().endswith(".jpeg"):
        # OpenCV 写入需要 BGR
        if img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, jpg_quality])
    else:
        cv2.imwrite(path, img)

    logger.debug(f"Saved: {path}")


# ---------------------------------------------------------------------------
# 色彩校正
# ---------------------------------------------------------------------------

def wavelet_color_correction(
    enhanced: np.ndarray,
    original: np.ndarray,
    level: int = 4,
) -> np.ndarray:
    """
    基于小波分解的色彩校正：保留增强图像的细节，同时纠正整体色偏。

    将增强图像的高频细节与原始图像的低频色彩信息融合。

    Args:
        enhanced: 增强后的 RGB 图像 (H,W,3) float32 [0,1]
        original: 原始输入 RGB 图像 (H,W,3) float32 [0,1]
        level: 小波分解层数

    Returns:
        np.ndarray: 色彩校正后的 RGB 图像 (H,W,3) float32 [0,1]
    """
    result = np.zeros_like(enhanced)
    for c in range(3):
        e_chan = enhanced[:, :, c]
        o_chan = original[:, :, c]

        # 使用高斯金字塔近似小波分解
        e_low = _gaussian_pyramid_down(e_chan, level)
        o_low = _gaussian_pyramid_down(o_chan, level)

        # 低频部分：融合原始图像的低频色彩
        e_low_up = _gaussian_pyramid_up(e_low, e_chan.shape, level)
        o_low_up = _gaussian_pyramid_up(o_low, o_chan.shape, level)

        # 高频 = 增强图 - 增强图低频；最终 = 原始图低频 + 增强图高频
        high_freq = e_chan - e_low_up
        result[:, :, c] = np.clip(o_low_up + high_freq, 0, 1)

    return result


def _gaussian_pyramid_down(img: np.ndarray, level: int) -> np.ndarray:
    """高斯金字塔下采样。"""
    dst = img.copy()
    for _ in range(level):
        dst = cv2.pyrDown(dst)
    return dst


def _gaussian_pyramid_up(img: np.ndarray, target_shape: Tuple[int, int], level: int) -> np.ndarray:
    """高斯金字塔上采样至目标尺寸。"""
    dst = img.copy()
    for _ in range(level):
        h, w = dst.shape
        dst = cv2.pyrUp(dst, dstsize=(w * 2, h * 2))
    # 裁剪至目标尺寸
    dst = dst[: target_shape[0], : target_shape[1]]
    return dst


# ---------------------------------------------------------------------------
# 边界处理
# ---------------------------------------------------------------------------

def pad_to_multiple(img: np.ndarray, multiple: int = 64) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    将图像填充至 multiple 的整数倍（反射填充）。

    Returns:
        padded_img, (original_h, original_w)
    """
    h, w = img.shape[:2]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple

    if pad_h == 0 and pad_w == 0:
        return img, (h, w)

    if img.ndim == 3:
        padded = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    else:
        padded = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)

    return padded, (h, w)


def crop_to_original(img: np.ndarray, original_size: Tuple[int, int]) -> np.ndarray:
    """裁剪回原始尺寸。"""
    h, w = original_size
    return img[:h, :w]


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------

def ensure_output_dir(path: str) -> str:
    """确保输出目录存在。"""
    os.makedirs(path, exist_ok=True)
    return path


def collect_image_paths(input_dir: str) -> list:
    """
    收集目录中所有图像文件路径，按文件名排序。

    Args:
        input_dir: 输入目录路径

    Returns:
        list of Path: 排序后的图像路径列表
    """
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
    paths = sorted(
        p for p in Path(input_dir).iterdir()
        if p.suffix.lower() in extensions
    )
    logger.info(f"Found {len(paths)} images in {input_dir}")
    return paths

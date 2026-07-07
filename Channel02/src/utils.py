"""
Utilities for image I/O, logging, and tensor conversion.
"""

import os
import logging
import sys
from typing import Optional

import numpy as np
import torch
import cv2
from PIL import Image


def setup_logger(name: str = "LightDiffEnhance", level: int = logging.INFO) -> logging.Logger:
    """Create a logger with console handler."""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        formatter = logging.Formatter(
            "[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def ensure_dir(path: str) -> str:
    """Create directory if it doesn't exist; return the path."""
    os.makedirs(path, exist_ok=True)
    return path


def load_image(image_path: str, as_tensor: bool = True, device: str = "cuda") -> torch.Tensor:
    """
    Load an image from disk.

    Args:
        image_path: Path to the input image.
        as_tensor: If True, return a torch.Tensor in [0,1] range, shape (1,C,H,W).
                   If False, return a numpy array in [0,255] uint8, shape (H,W,C).
        device: Target device (used only when as_tensor=True).

    Returns:
        torch.Tensor (1, 3, H, W) float32, or np.ndarray (H, W, 3) uint8.
    """
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    if not as_tensor:
        return img  # (H, W, C) BGR uint8

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
    return tensor.to(device)


def save_image(tensor: torch.Tensor, save_path: str) -> None:
    """
    Save a tensor as an image.

    Args:
        tensor: (1, 3, H, W) float32 in [0,1] or (3, H, W).
        save_path: Output file path.
    """
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)

    tensor = tensor.detach().cpu().clamp(0.0, 1.0)
    arr = (tensor.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ensure_dir(os.path.dirname(save_path) if os.path.dirname(save_path) else ".")
    cv2.imwrite(save_path, arr)


def image_to_tensor(image: np.ndarray, device: str = "cuda") -> torch.Tensor:
    """
    Convert a numpy image array to a torch tensor.

    Args:
        image: (H, W, C) BGR uint8 numpy array.
        device: Target device.

    Returns:
        (1, 3, H, W) float32 tensor in [0,1].
    """
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device)


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert a torch tensor to a numpy BGR image.

    Args:
        tensor: (1, 3, H, W) or (3, H, W) float32 in [0,1].

    Returns:
        (H, W, 3) BGR uint8 numpy array.
    """
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    tensor = tensor.detach().cpu().clamp(0.0, 1.0)
    arr = (tensor.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

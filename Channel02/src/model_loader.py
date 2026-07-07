"""
Model loading, checkpoint save/load, and weight management utilities.
"""

import os
from typing import Dict, Optional

import torch
import yaml

from .model import LightweightUNet
from .utils import ensure_dir, setup_logger

logger = setup_logger("ModelLoader")


def create_model_from_config(config_path: str) -> LightweightUNet:
    """
    Instantiate a LightweightUNet from a YAML config file.

    Args:
        config_path: Path to config.yaml.

    Returns:
        LightweightUNet instance.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model_cfg = config.get("model", {})
    model = LightweightUNet(
        in_channels=model_cfg.get("in_channels", 6),
        out_channels=model_cfg.get("out_channels", 3),
        model_channels=model_cfg.get("model_channels", 64),
        channel_mult=model_cfg.get("channel_mult", [1, 2, 4, 4]),
        num_res_blocks=model_cfg.get("num_res_blocks", 2),
        attention_resolutions=model_cfg.get("attention_resolutions", [16]),
        dropout=model_cfg.get("dropout", 0.0),
        num_train_timesteps=model_cfg.get("num_train_timesteps", 1000),
    )

    param_count = model.get_parameter_count()
    logger.info(f"Model created: {param_count:,} parameters")
    return model


def load_model(
    config_path: str,
    checkpoint_path: Optional[str] = None,
    device: str = "cuda",
) -> LightweightUNet:
    """
    Create a model and optionally load weights from a checkpoint.

    Args:
        config_path: Path to config YAML.
        checkpoint_path: Path to .pth checkpoint file (optional).
        device: Target device.

    Returns:
        LightweightUNet with loaded weights.
    """
    model = create_model_from_config(config_path)
    model = model.to(device)

    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        logger.info(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

        # Handle different checkpoint formats
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        model.load_state_dict(state_dict, strict=True)
        logger.info("Checkpoint loaded successfully.")
    elif checkpoint_path is not None:
        logger.warning(f"Checkpoint not found at {checkpoint_path}; using random initialization.")
    else:
        logger.info("No checkpoint provided; using random initialization.")

    return model


def save_checkpoint(
    model: torch.nn.Module,
    save_path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: Optional[int] = None,
    loss: Optional[float] = None,
    extra_info: Optional[Dict] = None,
) -> None:
    """
    Save model checkpoint with optional training metadata.

    Args:
        model: The model to save.
        save_path: Output .pth file path.
        optimizer: Optional optimizer state.
        epoch: Current epoch number.
        loss: Current loss value.
        extra_info: Any additional metadata dict.
    """
    ensure_dir(os.path.dirname(save_path))

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_class": model.__class__.__name__,
    }

    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    if epoch is not None:
        checkpoint["epoch"] = epoch
    if loss is not None:
        checkpoint["loss"] = loss
    if extra_info is not None:
        checkpoint["extra"] = extra_info

    torch.save(checkpoint, save_path)
    logger.info(f"Checkpoint saved to {save_path}")


def load_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cuda",
) -> Dict:
    """
    Load a checkpoint and restore model/optimizer state.

    Args:
        checkpoint_path: Path to .pth file.
        model: Model to load weights into.
        optimizer: Optional optimizer to restore state.
        device: Target device.

    Returns:
        Dict with checkpoint metadata (epoch, loss, etc.).
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    elif "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"], strict=True)
    else:
        model.load_state_dict(checkpoint, strict=True)

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    logger.info(f"Checkpoint loaded from {checkpoint_path}")

    return {
        "epoch": checkpoint.get("epoch", 0),
        "loss": checkpoint.get("loss", None),
        "extra": checkpoint.get("extra", {}),
    }

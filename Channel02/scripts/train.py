#!/usr/bin/env python3
"""
Training script for LightDiffEnhance (skeleton).

Trains the lightweight conditional diffusion UNet on paired image data
(degraded + ground truth). Uses standard DDPM training with MSE loss.

Training data should be organized as:
    data/train/
    ├── degraded/
    │   ├── 001.png
    │   ├── 002.png
    │   └── ...
    └── gt/
        ├── 001.png
        ├── 002.png
        └── ...

Usage:
    python scripts/train.py --config config/config.yaml \\
        --train_degraded_dir data/train/degraded \\
        --train_gt_dir data/train/gt \\
        --output_dir weights \\
        --epochs 200 --batch_size 4 --lr 1e-4
"""

import argparse
import os
import sys
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import autocast, GradScaler
import yaml
from tqdm import tqdm
import cv2

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import LightweightUNet
from src.model_loader import create_model_from_config, save_checkpoint, load_checkpoint
from src.utils import ensure_dir, setup_logger

logger = setup_logger("Train")


# ============================================================================
# Dataset
# ============================================================================

class PairedImageDataset(Dataset):
    """
    Dataset for training: loads paired (degraded, ground truth) images.

    Expects matching filenames in degraded_dir and gt_dir.
    Randomly crops to patch_size during training.
    """

    def __init__(
        self,
        degraded_dir: str,
        gt_dir: str,
        patch_size: int = 256,
        training: bool = True,
    ):
        self.degraded_dir = Path(degraded_dir)
        self.gt_dir = Path(gt_dir)
        self.patch_size = patch_size
        self.training = training

        # Find paired images (matching filenames)
        degraded_files = set(p.stem for p in self.degraded_dir.glob("*")
                            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
        gt_files = set(p.stem for p in self.gt_dir.glob("*")
                       if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})

        self.paired_names = sorted(degraded_files & gt_files)

        if not self.paired_names:
            raise FileNotFoundError(
                f"No paired images found between {degraded_dir} and {gt_dir}"
            )

        logger.info(f"Found {len(self.paired_names)} paired images")

    def __len__(self):
        return len(self.paired_names)

    def __getitem__(self, idx):
        name = self.paired_names[idx]

        # Find actual file (try common extensions)
        degraded_path = self._find_file(self.degraded_dir, name)
        gt_path = self._find_file(self.gt_dir, name)

        degraded = self._load_image(str(degraded_path))
        gt = self._load_image(str(gt_path))

        # Random crop for training
        if self.training:
            degraded, gt = self._random_crop(degraded, gt, self.patch_size)

        # Random horizontal flip
        if self.training and random.random() > 0.5:
            degraded = torch.flip(degraded, dims=[2])
            gt = torch.flip(gt, dims=[2])

        return degraded, gt

    def _find_file(self, directory: Path, stem: str) -> Path:
        """Find a file by stem, trying common extensions."""
        for ext in [".png", ".jpg", ".jpeg", ".bmp"]:
            path = directory / f"{stem}{ext}"
            if path.exists():
                return path
        raise FileNotFoundError(f"Cannot find {stem}.* in {directory}")

    def _load_image(self, path: str) -> torch.Tensor:
        """Load image as (3, H, W) float tensor in [0, 1]."""
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"Failed to load: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        return torch.from_numpy(img).permute(2, 0, 1)

    @staticmethod
    def _random_crop(
        img_a: torch.Tensor,
        img_b: torch.Tensor,
        crop_size: int,
    ) -> tuple:
        """Random same-location crop from a pair of images."""
        _, h, w = img_a.shape
        if h < crop_size or w < crop_size:
            # Pad if image is too small
            pad_h = max(0, crop_size - h)
            pad_w = max(0, crop_size - w)
            img_a = F.pad(img_a, (0, pad_w, 0, pad_h), mode="reflect")
            img_b = F.pad(img_b, (0, pad_w, 0, pad_h), mode="reflect")
            h, w = img_a.shape[1], img_a.shape[2]

        top = random.randint(0, h - crop_size)
        left = random.randint(0, w - crop_size)

        return (
            img_a[:, top:top + crop_size, left:left + crop_size],
            img_b[:, top:top + crop_size, left:left + crop_size],
        )


# ============================================================================
# Noise Schedule Utilities
# ============================================================================

def get_noise_schedule(num_timesteps=1000, beta_start=0.0001, beta_end=0.02, device="cuda"):
    """Create DDPM noise schedule."""
    betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return betas, alphas, alphas_cumprod


def q_sample(clean: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor,
             alphas_cumprod: torch.Tensor) -> torch.Tensor:
    """
    Forward diffusion: x_t = sqrt(alpha_t) * x_0 + sqrt(1 - alpha_t) * epsilon.

    Args:
        clean: (B, C, H, W) clean image x_0.
        noise: (B, C, H, W) random Gaussian noise epsilon.
        timesteps: (B,) timestep indices.
        alphas_cumprod: (T,) cumulative alpha products.

    Returns:
        (B, C, H, W) noisy image x_t.
    """
    alpha_t = alphas_cumprod[timesteps].view(-1, 1, 1, 1)
    return alpha_t.sqrt() * clean + (1.0 - alpha_t).sqrt() * noise


# ============================================================================
# Training Loop
# ============================================================================

def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: GradScaler,
    alphas_cumprod: torch.Tensor,
    num_train_timesteps: int,
    device: str,
    epoch: int,
    use_amp: bool = True,
) -> float:
    """Train for one epoch. Returns average loss."""
    model.train()
    total_loss = 0.0
    num_batches = len(dataloader)

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}", unit="batch")
    for batch_idx, (degraded, gt) in enumerate(pbar):
        degraded = degraded.to(device)
        gt = gt.to(device)
        batch_size = degraded.shape[0]

        # Sample random timesteps
        timesteps = torch.randint(0, num_train_timesteps, (batch_size,), device=device)

        # Sample noise
        noise = torch.randn_like(gt)

        # Forward diffusion: create noisy sample
        noisy = q_sample(gt, noise, timesteps, alphas_cumprod)

        # Model input: concatenate degraded (condition) with noisy image
        model_input = torch.cat([degraded, noisy], dim=1)  # (B, 6, H, W)

        # Forward pass + loss
        with autocast(enabled=use_amp):
            noise_pred = model(model_input, timesteps)
            loss = F.mse_loss(noise_pred, noise)

        # Backward
        optimizer.zero_grad()
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()

        # Update progress bar
        pbar.set_postfix({"loss": f"{loss.item():.6f}", "lr": f"{scheduler.get_last_lr()[0]:.2e}"})

    scheduler.step()
    return total_loss / num_batches


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Train LightDiffEnhance")
    # Config
    parser.add_argument("--config", type=str, default="config/config.yaml",
                       help="Path to model config.")
    # Data
    parser.add_argument("--train_degraded_dir", type=str, required=True,
                       help="Directory of degraded training images.")
    parser.add_argument("--train_gt_dir", type=str, required=True,
                       help="Directory of ground truth training images.")
    parser.add_argument("--patch_size", type=int, default=256,
                       help="Random crop patch size.")
    # Training
    parser.add_argument("--output_dir", type=str, default="weights",
                       help="Directory to save checkpoints.")
    parser.add_argument("--epochs", type=int, default=200,
                       help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=4,
                       help="Batch size per GPU.")
    parser.add_argument("--lr", type=float, default=1e-4,
                       help="Learning rate.")
    parser.add_argument("--weight_decay", type=float, default=1e-6,
                       help="Weight decay for AdamW.")
    parser.add_argument("--num_workers", type=int, default=4,
                       help="DataLoader workers.")
    # Resume
    parser.add_argument("--resume", type=str, default=None,
                       help="Resume from checkpoint.")
    # Mixed precision
    parser.add_argument("--no_amp", action="store_true",
                       help="Disable automatic mixed precision.")
    # Device
    parser.add_argument("--device", type=str, default="cuda",
                       help="Training device.")
    # Logging
    parser.add_argument("--save_every", type=int, default=10,
                       help="Save checkpoint every N epochs.")
    parser.add_argument("--val_every", type=int, default=5,
                       help="Validate every N epochs.")
    args = parser.parse_args()

    # ---- Setup ----
    ensure_dir(args.output_dir)
    device = args.device
    use_amp = not args.no_amp and device.startswith("cuda")

    # Load config for model hyperparams
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model_cfg = config.get("model", {})
    num_train_timesteps = model_cfg.get("num_train_timesteps", 1000)
    beta_start = model_cfg.get("beta_start", 0.0001)
    beta_end = model_cfg.get("beta_end", 0.02)

    # ---- Data ----
    dataset = PairedImageDataset(
        degraded_dir=args.train_degraded_dir,
        gt_dir=args.train_gt_dir,
        patch_size=args.patch_size,
        training=True,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    logger.info(f"Dataset: {len(dataset)} images, {len(dataloader)} batches/epoch")

    # ---- Model ----
    model = create_model_from_config(args.config)
    model = model.to(device)
    logger.info(f"Model: {model.get_parameter_count():,} parameters")

    # ---- Optimizer & Scheduler ----
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    # ---- AMP Scaler ----
    scaler = GradScaler(enabled=use_amp)

    # ---- Noise Schedule ----
    _, _, alphas_cumprod = get_noise_schedule(
        num_train_timesteps, beta_start, beta_end, device=device
    )

    # ---- Resume ----
    start_epoch = 0
    if args.resume:
        meta = load_checkpoint(args.resume, model, optimizer, device=device)
        start_epoch = meta.get("epoch", 0)
        logger.info(f"Resumed from epoch {start_epoch}")

    # ---- Training Loop ----
    logger.info(f"Starting training: {args.epochs} epochs, batch_size={args.batch_size}, lr={args.lr}")
    best_loss = float("inf")

    for epoch in range(start_epoch + 1, args.epochs + 1):
        avg_loss = train_one_epoch(
            model=model,
            dataloader=dataloader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            alphas_cumprod=alphas_cumprod,
            num_train_timesteps=num_train_timesteps,
            device=device,
            epoch=epoch,
            use_amp=use_amp,
        )

        logger.info(f"Epoch {epoch}/{args.epochs} — Avg Loss: {avg_loss:.6f}")

        # Save best
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_checkpoint(
                model, optimizer=optimizer, epoch=epoch, loss=avg_loss,
                save_path=os.path.join(args.output_dir, "best_model.pth"),
            )
            logger.info(f"  → New best model (loss={best_loss:.6f})")

        # Save periodic
        if epoch % args.save_every == 0:
            save_checkpoint(
                model, optimizer=optimizer, epoch=epoch, loss=avg_loss,
                save_path=os.path.join(args.output_dir, f"checkpoint_epoch_{epoch:04d}.pth"),
            )

    # Final save
    save_checkpoint(
        model, optimizer=optimizer, epoch=args.epochs, loss=avg_loss,
        save_path=os.path.join(args.output_dir, "final_model.pth"),
    )

    logger.info(f"Training complete! Best loss: {best_loss:.6f}")
    logger.info(f"Models saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

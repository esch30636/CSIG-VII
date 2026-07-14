"""
TorchScript export for LightDiffEnhance (LightweightUNet).

Exports the trained conditional UNet via torch.jit.trace so it can be loaded
by the competition runner.  The exported model accepts:

    (concatenated_input [B, 6, H, W], timestep [B])  →  noise_prediction [B, 3, H, W]

Usage:
    python -m src.export --checkpoint weights/best_model.pth
    python -m src.export --checkpoint weights/best_model.pth --fp16 --output model_dir/your_model.pt
"""

import argparse
import os
import shutil
import sys

import torch
import yaml

from .model import LightweightUNet
from .model_loader import create_model_from_config, load_checkpoint
from .utils import ensure_dir, setup_logger

logger = setup_logger("Export")


def export_model(
    model: torch.nn.Module,
    input_shape: tuple = (1, 6, 512, 512),
    timestep_sample: int = 0,
    output_path: str = "model_dir/your_model.pt",
    optimize: bool = True,
    use_fp16: bool = False,
) -> None:
    """
    Export a LightweightUNet to TorchScript via torch.jit.trace.

    Args:
        model:           The trained LightweightUNet (already on target device).
        input_shape:     Shape of the concatenated input [B, C, H, W].
        timestep_sample: Dummy timestep value for tracing.
        output_path:     Save path for the .pt file.
        optimize:        Apply torch.jit.optimize_for_inference.
        use_fp16:        Convert model & inputs to fp16 before tracing.
    """
    model.eval()
    device = next(model.parameters()).device

    # ---- Optional fp16 conversion ----
    if use_fp16:
        logger.info("Converting model to fp16 ...")
        model = model.half()
        dtype = torch.float16
    else:
        dtype = torch.float32

    # ---- Create dummy inputs ----
    dummy_input = torch.randn(*input_shape, device=device, dtype=dtype)
    dummy_timestep = torch.tensor([timestep_sample], device=device, dtype=torch.long)

    logger.info(f"Tracing model with input shape {input_shape}, dtype={dtype} ...")

    with torch.no_grad():
        traced_model = torch.jit.trace(
            model, (dummy_input, dummy_timestep), strict=False
        )

    # Optional: optimize for inference
    if optimize:
        logger.info("Applying torch.jit.optimize_for_inference ...")
        traced_model = torch.jit.optimize_for_inference(traced_model)

    # Freeze (inline constants, fold adjacent ops)
    traced_model = torch.jit.freeze(traced_model)

    # Save
    ensure_dir(os.path.dirname(output_path) if os.path.dirname(output_path) else ".")
    torch.jit.save(traced_model, output_path)
    logger.info(f"Model exported to {output_path}")

    # Quick validation: reload and test
    _validate_export(output_path, input_shape, timestep_sample, device, dtype)


def _validate_export(
    export_path: str,
    input_shape: tuple,
    timestep_sample: int,
    device: str,
    dtype: torch.dtype = torch.float32,
) -> None:
    """Reload the exported model and run a forward pass to validate."""
    logger.info("Validating exported model ...")

    loaded = torch.jit.load(export_path, map_location=device)
    loaded.eval()

    dummy_input = torch.randn(*input_shape, device=device, dtype=dtype)
    dummy_timestep = torch.tensor([timestep_sample], device=device, dtype=torch.long)

    with torch.no_grad():
        output = loaded(dummy_input, dummy_timestep)

    expected_shape = (input_shape[0], 3, input_shape[2], input_shape[3])
    if output.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected output shape: {output.shape} vs expected {expected_shape}"
        )

    param_count = sum(p.numel() for p in loaded.parameters())
    logger.info(
        f"Validation passed!  Output shape: {output.shape}, "
        f"Parameters: {param_count:,},  dtype: {dtype}"
    )


def _write_model_dir_config(output_dir: str, use_fp16: bool) -> None:
    """
    Write (or update) model_dir/config.yaml so the runner knows how to load
    the exported model.
    """
    config_path = os.path.join(output_dir, "config.yaml")

    # Preserve existing config if present
    existing = {}
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            existing = yaml.safe_load(f) or {}

    # Merge / set required fields
    config = {
        "model": {
            "name": "LightDiffEnhance",
            "model_file": "your_model.pt",
            "num_train_timesteps": 1000,
            "beta_start": 0.0001,
            "beta_end": 0.02,
        },
        "inference": {
            "num_inference_steps": 4,
            "eta": 0.0,
        },
    }

    # Deep-merge existing over defaults
    for section in config:
        if section in existing:
            config[section].update(existing[section])

    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    logger.info(f"Config written to {config_path}")


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Export LightweightUNet to TorchScript for competition submission"
    )
    parser.add_argument(
        "--config", type=str, default="config/config.yaml",
        help="Path to model config YAML.",
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to trained model checkpoint (.pth).",
    )
    parser.add_argument(
        "--output", type=str, default="model_dir/your_model.pt",
        help="Output path for the exported .pt file.",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device to use for export.",
    )
    parser.add_argument(
        "--fp16", action="store_true",
        help="Export model in fp16 precision (required for fair speed comparison).",
    )
    parser.add_argument(
        "--no-optimize", action="store_true",
        help="Skip torch.jit.optimize_for_inference.",
    )
    parser.add_argument(
        "--no-config", action="store_true",
        help="Skip writing config.yaml to the output directory.",
    )
    args = parser.parse_args()

    # Load config for model hyper-params & export settings
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    export_cfg = cfg.get("export", {})
    input_shape = tuple(export_cfg.get("input_shape", [1, 6, 512, 512]))
    timestep_sample = export_cfg.get("timestep_sample", 0)

    # ---- Build model & load weights ----
    model = create_model_from_config(args.config)
    model = model.to(args.device)
    load_checkpoint(args.checkpoint, model, device=args.device)

    # ---- Export ----
    export_model(
        model=model,
        input_shape=input_shape,
        timestep_sample=timestep_sample,
        output_path=args.output,
        optimize=not args.no_optimize,
        use_fp16=args.fp16,
    )

    # ---- Write model_dir config (for runner compatibility) ----
    if not args.no_config:
        output_dir = os.path.dirname(args.output) or "."
        _write_model_dir_config(output_dir, use_fp16=args.fp16)

    logger.info("Export complete.  Ready for submission.")


if __name__ == "__main__":
    main()

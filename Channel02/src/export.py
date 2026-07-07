"""
TorchScript export for the lightweight diffusion UNet.

Exports the model via torch.jit.trace for cross-platform execution.
The exported model accepts (concatenated_degraded_and_noisy, timestep)
and returns the predicted noise. The DDIM sampling loop runs in the
runner script.
"""

import argparse
import os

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
) -> None:
    """
    Export a LightweightUNet to TorchScript via torch.jit.trace.

    Args:
        model: The trained LightweightUNet.
        input_shape: Shape of the concatenated input [B, C, H, W].
        timestep_sample: Dummy timestep value for tracing.
        output_path: Save path for the .pt file.
        optimize: Apply torch.jit.optimize_for_inference if True.
    """
    model.eval()
    device = next(model.parameters()).device

    # Create dummy inputs for tracing
    dummy_input = torch.randn(*input_shape, device=device)
    dummy_timestep = torch.tensor([timestep_sample], device=device, dtype=torch.long)

    logger.info(f"Tracing model with input shape {input_shape}...")

    with torch.no_grad():
        traced_model = torch.jit.trace(model, (dummy_input, dummy_timestep), strict=False)

    # Optional: optimize for inference
    if optimize:
        logger.info("Applying torch.jit.optimize_for_inference...")
        traced_model = torch.jit.optimize_for_inference(traced_model)

    # Freeze the model
    traced_model = torch.jit.freeze(traced_model)

    # Save
    ensure_dir(os.path.dirname(output_path))
    torch.jit.save(traced_model, output_path)
    logger.info(f"Model exported to {output_path}")

    # Quick validation: reload and test
    _validate_export(output_path, input_shape, timestep_sample, device)


def _validate_export(
    export_path: str,
    input_shape: tuple,
    timestep_sample: int,
    device: str,
) -> None:
    """Reload the exported model and run a forward pass to validate."""
    logger.info("Validating exported model...")

    loaded = torch.jit.load(export_path, map_location=device)
    loaded.eval()

    dummy_input = torch.randn(*input_shape, device=device)
    dummy_timestep = torch.tensor([timestep_sample], device=device, dtype=torch.long)

    with torch.no_grad():
        output = loaded(dummy_input, dummy_timestep)

    expected_shape = (input_shape[0], 3, input_shape[2], input_shape[3])
    assert output.shape == expected_shape, f"Unexpected output shape: {output.shape} vs expected {expected_shape}"

    param_count = sum(p.numel() for p in loaded.parameters())
    logger.info(f"Validation passed! Output shape: {output.shape}, Parameters: {param_count:,}")


def main():
    parser = argparse.ArgumentParser(
        description="Export Lightweight UNet to TorchScript for competition submission"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to model config YAML.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained model checkpoint (.pth).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="model_dir/your_model.pt",
        help="Output path for the exported .pt file.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use for export.",
    )
    parser.add_argument(
        "--no-optimize",
        action="store_true",
        help="Skip torch.jit.optimize_for_inference.",
    )
    args = parser.parse_args()

    # Load config for input shape
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    export_cfg = config.get("export", {})
    input_shape = tuple(export_cfg.get("input_shape", [1, 6, 512, 512]))
    timestep_sample = export_cfg.get("timestep_sample", 0)

    # Create model and load checkpoint
    model = create_model_from_config(args.config)
    model = model.to(args.device)
    load_checkpoint(args.checkpoint, model, device=args.device)

    # Export
    export_model(
        model=model,
        input_shape=input_shape,
        timestep_sample=timestep_sample,
        output_path=args.output,
        optimize=not args.no_optimize,
    )


if __name__ == "__main__":
    main()

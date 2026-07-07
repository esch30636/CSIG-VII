#!/usr/bin/env python3
"""
CSIG-6 Track 2: Main Entry Point
Efficient Diffusion-based Image Enhancement

Usage:
    # Process all images in a directory
    python run.py --input_dir data/test --output_dir output_dir

    # Process a single image
    python run.py --input data/test/case1.png --output output_dir/case1.jpg

    # Custom settings
    python run.py --input_dir data/test --output_dir output_dir \\
                  --num_steps 4 --tile_size 512 --tile_overlap 64 \\
                  --device cuda:0
"""

import argparse
import os
import sys
import time
from pathlib import Path

import yaml

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.model_loader import load_model
from src.pipeline import DiffusionEnhancePipeline
from src.tile_processor import TileProcessor
from src.utils import load_image, save_image, ensure_dir, setup_logger

logger = setup_logger("Run")


def parse_args():
    parser = argparse.ArgumentParser(
        description="LightDiffEnhance: Efficient Diffusion Image Enhancement"
    )
    # Input / Output
    parser.add_argument(
        "--input", type=str, default=None,
        help="Path to a single input image.",
    )
    parser.add_argument(
        "--input_dir", type=str, default=None,
        help="Directory containing input images.",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Path for a single output image.",
    )
    parser.add_argument(
        "--output_dir", type=str, default="output_dir",
        help="Directory for output images (batch mode).",
    )

    # Model
    parser.add_argument(
        "--config", type=str, default="config/config.yaml",
        help="Path to model configuration YAML.",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to trained model checkpoint (.pth).",
    )

    # Inference
    parser.add_argument(
        "--num_steps", type=int, default=None,
        help="Number of DDIM inference steps (overrides config).",
    )
    parser.add_argument(
        "--tile_size", type=int, default=None,
        help="Tile size for 4K processing (overrides config).",
    )
    parser.add_argument(
        "--tile_overlap", type=int, default=None,
        help="Tile overlap for blending (overrides config).",
    )

    # Device
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device for inference (cuda, cuda:0, cpu).",
    )

    return parser.parse_args()


def get_config(config_path: str) -> dict:
    """Load YAML config file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_image_paths(input_path: str, input_dir: str) -> list:
    """Collect all image paths to process."""
    if input_path is not None:
        return [input_path]

    if input_dir is not None:
        supported_formats = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
        paths = []
        for ext in supported_formats:
            paths.extend(Path(input_dir).glob(f"*{ext}"))
            paths.extend(Path(input_dir).glob(f"*{ext.upper()}"))
        paths = sorted(set(paths))
        if not paths:
            raise FileNotFoundError(f"No images found in {input_dir}")
        return [str(p) for p in paths]

    raise ValueError("Either --input or --input_dir must be specified.")


def get_output_path(input_path: str, output_path: str, output_dir: str) -> str:
    """Determine output file path for a given input."""
    if output_path is not None:
        return output_path

    input_stem = Path(input_path).stem
    return os.path.join(output_dir, f"{input_stem}.jpg")


def process_single_image(
    image_path: str,
    pipeline: DiffusionEnhancePipeline,
    tile_processor: TileProcessor,
    device: str,
) -> "torch.Tensor":
    """Load, tile-process, and return an enhanced image tensor."""
    logger.info(f"Processing: {image_path}")

    # Load image
    degraded = load_image(image_path, as_tensor=True, device=device)

    # Process (auto-tiles if > tile_size)
    enhanced = tile_processor.process(
        image=degraded,
        process_fn=pipeline.enhance,
        show_progress=True,
    )

    return enhanced


def main():
    args = parse_args()

    # Load config
    config = get_config(args.config)
    inference_cfg = config.get("inference", {})

    # Merge CLI args with config
    num_steps = args.num_steps or inference_cfg.get("num_inference_steps", 4)
    tile_size = args.tile_size or inference_cfg.get("tile_size", 512)
    tile_overlap = args.tile_overlap or inference_cfg.get("tile_overlap", 64)
    device = args.device

    if not torch.cuda.is_available() and device.startswith("cuda"):
        logger.warning("CUDA not available, falling back to CPU.")
        device = "cpu"

    # Validate inputs
    image_paths = get_image_paths(args.input, args.input_dir)
    logger.info(f"Found {len(image_paths)} image(s) to process")

    if args.output is not None and len(image_paths) > 1:
        logger.warning("--output specified but multiple inputs found; will use --output_dir naming.")

    # Load model
    logger.info("Loading model...")
    model = load_model(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device=device,
    )
    param_count = model.get_parameter_count()
    logger.info(f"Model parameters: {param_count:,}")

    # Create pipeline
    pipeline = DiffusionEnhancePipeline(
        model=model,
        num_inference_steps=num_steps,
        eta=inference_cfg.get("eta", 0.0),
        device=device,
    )

    # Create tile processor
    tile_processor = TileProcessor(
        tile_size=tile_size,
        tile_overlap=tile_overlap,
        device=device,
    )

    # Ensure output directory exists
    ensure_dir(args.output_dir)

    # Process all images
    total_time = 0.0
    for i, image_path in enumerate(image_paths):
        output_path = get_output_path(image_path, args.output, args.output_dir)

        t_start = time.time()
        enhanced = process_single_image(image_path, pipeline, tile_processor, device)
        elapsed = time.time() - t_start
        total_time += elapsed

        save_image(enhanced, output_path)
        logger.info(f"[{i+1}/{len(image_paths)}] Saved: {output_path} ({elapsed:.2f}s)")

    # Summary
    avg_time = total_time / len(image_paths) if image_paths else 0
    logger.info(f"Done! Processed {len(image_paths)} images in {total_time:.1f}s (avg {avg_time:.2f}s/image)")


if __name__ == "__main__":
    import torch
    main()

#!/usr/bin/env python3
"""
CSIG-6 Track 2: Speed Test Runner (Competition Submission)

This script loads the exported TorchScript model and runs inference on a
512×512 input image. It is used by the competition organizers to measure
inference latency.

The runner must be self-contained and work with the exported .pt file.

Expected usage by evaluation system:
    from runner import Runner
    runner = Runner("model_dir/your_model.pt")
    output = runner.run(input_tensor)  # input_tensor: (1, 3, 512, 512) on GPU

Or as a standalone test:
    python runner.py --model model_dir/your_model.pt --input data/test/case1.png
"""

import argparse
import os
import sys
import time
from typing import Optional

import torch


# ============================================================================
# DDIM Scheduler (self-contained for submission)
# ============================================================================

class DDIMScheduler:
    """
    Minimal DDIM scheduler for use with the exported model.
    Implements deterministic DDIM reverse process.
    """

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
    ):
        self.num_train_timesteps = num_train_timesteps

        betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)

    def get_timesteps(self, num_inference_steps: int, device: str = "cuda") -> torch.Tensor:
        """Get evenly-spaced DDIM timesteps in descending order."""
        step_ratio = self.num_train_timesteps // num_inference_steps
        timesteps = (
            torch.arange(0, num_inference_steps, device=device) * step_ratio
        )
        return timesteps.flip(0).long()

    def step(
        self,
        model_output: torch.Tensor,
        timestep: torch.Tensor,
        prev_timestep: torch.Tensor,
        sample: torch.Tensor,
    ) -> torch.Tensor:
        """
        Perform one DDIM step.

        Args:
            model_output: Predicted noise from the model.
            timestep: Current timestep index.
            prev_timestep: Previous timestep index.
            sample: Current noisy sample x_t.

        Returns:
            x_{t-1}: Sample at the previous timestep.
        """
        alpha_t = self.alphas_cumprod[timestep].to(sample.device)
        alpha_prev = (
            self.alphas_cumprod[prev_timestep].to(sample.device)
            if prev_timestep >= 0
            else torch.tensor(1.0, device=sample.device)
        )

        # Predict x0
        beta_t = 1.0 - alpha_t
        pred_x0 = (sample - beta_t.sqrt() * model_output) / alpha_t.sqrt().clamp(min=1e-8)

        # DDIM transition
        beta_prev = 1.0 - alpha_prev
        x_prev = alpha_prev.sqrt() * pred_x0 + beta_prev.sqrt().clamp(min=0) * model_output

        return x_prev


# ============================================================================
# Runner Class (main interface for evaluation)
# ============================================================================

class Runner:
    """
    Competition runner that loads an exported TorchScript model and
    performs diffusion-based enhancement on a 512×512 input.

    Usage:
        runner = Runner("model_dir/your_model.pt")
        output = runner.run(input_tensor)
    """

    def __init__(
        self,
        model_path: str,
        num_inference_steps: int = 4,
        device: Optional[str] = None,
    ):
        """
        Args:
            model_path: Path to the exported TorchScript .pt file.
            num_inference_steps: Number of DDIM sampling steps.
            device: Device string. Auto-detected if None.
        """
        self.num_inference_steps = num_inference_steps

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Load the traced model
        self.model = torch.jit.load(model_path, map_location=self.device)
        self.model.eval()

        # Initialize DDIM scheduler
        self.scheduler = DDIMScheduler()

    def run(self, input_image: torch.Tensor) -> torch.Tensor:
        """
        Enhance a degraded input image.

        Args:
            input_image: (1, 3, 512, 512) float tensor in [0, 1] on GPU.

        Returns:
            (1, 3, 512, 512) enhanced image in [0, 1].
        """
        # Ensure input is on the correct device
        if input_image.device != torch.device(self.device):
            input_image = input_image.to(self.device)

        # Ensure float32
        if input_image.dtype != torch.float32:
            input_image = input_image.float()

        # Start from random noise
        noisy = torch.randn_like(input_image)
        degraded = input_image

        # Get DDIM timesteps
        timesteps = self.scheduler.get_timesteps(
            self.num_inference_steps, device=self.device
        )

        # DDIM reverse process
        with torch.no_grad():
            for i, t in enumerate(timesteps):
                prev_t = timesteps[i - 1] if i > 0 else torch.tensor(-1, device=self.device)

                # Concatenate condition with noisy image
                model_input = torch.cat([degraded, noisy], dim=1)

                # Model forward (predicted noise)
                noise_pred = self.model(model_input, t.unsqueeze(0))

                # DDIM step
                noisy = self.scheduler.step(noise_pred, t, prev_t, noisy)

        # Clamp to valid range
        output = noisy.clamp(0.0, 1.0)

        return output

    def benchmark(self, input_image: torch.Tensor, warmup: int = 3, repeats: int = 10) -> dict:
        """
        Benchmark inference latency.

        Args:
            input_image: (1, 3, 512, 512) tensor.
            warmup: Number of warmup runs.
            repeats: Number of timed runs.

        Returns:
            Dict with timing statistics (ms).
        """
        # Warmup
        for _ in range(warmup):
            _ = self.run(input_image)

        # Sync and time
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()

        times = []
        for _ in range(repeats):
            t_start = time.perf_counter()
            _ = self.run(input_image)
            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t_start) * 1000.0)  # ms

        return {
            "mean_ms": sum(times) / len(times),
            "min_ms": min(times),
            "max_ms": max(times),
            "std_ms": (sum((t - sum(times) / len(times)) ** 2 for t in times) / len(times)) ** 0.5,
        }


# ============================================================================
# Standalone test
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Speed-test the exported model")
    parser.add_argument("--model", type=str, required=True, help="Path to exported .pt model.")
    parser.add_argument("--input", type=str, help="Path to a test image (optional).")
    parser.add_argument("--steps", type=int, default=4, help="Number of DDIM steps.")
    parser.add_argument("--device", type=str, default=None, help="Device override.")
    parser.add_argument("--benchmark", action="store_true", help="Run full benchmark.")
    args = parser.parse_args()

    print("=" * 60)
    print("CSIG-6 Track 2: Runner Speed Test")
    print("=" * 60)

    # Create runner
    runner = Runner(
        model_path=args.model,
        num_inference_steps=args.steps,
        device=args.device,
    )
    print(f"Device: {runner.device}")
    print(f"Inference steps: {runner.num_inference_steps}")

    # Create or load input
    if args.input and os.path.exists(args.input):
        from PIL import Image
        import numpy as np

        img = Image.open(args.input).convert("RGB")
        img = img.resize((512, 512), Image.LANCZOS)
        arr = np.array(img).astype(np.float32) / 255.0
        input_tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        input_tensor = input_tensor.to(runner.device)
        print(f"Loaded input: {args.input}")
    else:
        # Random input for benchmark
        input_tensor = torch.randn(1, 3, 512, 512, device=runner.device).clamp(0, 1)
        print("Using random input tensor (no --input provided)")

    # Benchmark
    if args.benchmark:
        stats = runner.benchmark(input_tensor)
        print(f"\nBenchmark results ({stats['mean_ms']:.1f}ms avg over {10} runs):")
        print(f"  Mean: {stats['mean_ms']:.2f} ms")
        print(f"  Min:  {stats['min_ms']:.2f} ms")
        print(f"  Max:  {stats['max_ms']:.2f} ms")
        print(f"  Std:  {stats['std_ms']:.2f} ms")
    else:
        t_start = time.perf_counter()
        output = runner.run(input_tensor)
        if runner.device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - t_start) * 1000.0
        print(f"\nSingle inference: {elapsed:.2f} ms")
        print(f"Output shape: {output.shape}")

    print("\nDone!")


if __name__ == "__main__":
    main()

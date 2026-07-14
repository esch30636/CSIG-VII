#!/usr/bin/env python3
"""
CSIG-6 Track 2: LightDiffEnhance Runner (Competition Submission)

Self-contained inference runner compatible with the official evaluation interface.
The competition evaluation system imports this as:

    from runner import Runner
    runner = Runner("model_dir")
    output = runner.infer(input_tensor)       # input: (1,3,512,512) in [-1,1]

Or standalone test:

    python runner.py --model_dir model_dir --input data/test/case1.png

Architecture notes (differences from the OSEDiff reference):
  - Pixel-space conditional diffusion UNet (~15M params)
  - No RAM/CLIP text conditioning; the model is purely visual
  - The `prompt` argument to infer() is accepted for interface compatibility
    but ignored internally (the UNet does not condition on text).
  - DDIM sampling loop lives here (not inside the exported .pt), so the
    competition speed measurement covers the full end-to-end pipeline.
"""

import argparse
import os
import sys
import time
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
import yaml


# ============================================================================
# DDIM Scheduler
# ============================================================================

class DDIMScheduler:
    """
    Deterministic DDIM reverse-process scheduler.

    Implements the standard DDIM formulation (Song et al. 2021) so that
    the sampling quality matches what pipeline.py produces during batch
    inference.  The schedule is precomputed on construction; the step()
    method is pure math with no learnable parameters.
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

    def get_timesteps(
        self, num_inference_steps: int, device: str = "cuda"
    ) -> torch.Tensor:
        """
        Evenly-spaced DDIM timesteps in descending order.

        Returns (N,) long tensor, e.g. [750, 500, 250, 0] for 4 steps.
        """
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
        eta: float = 0.0,
    ) -> torch.Tensor:
        """
        Single DDIM reverse step.

        Args:
            model_output: Predicted noise ε_θ(x_t, t)  [B, C, H, W].
            timestep:     Current timestep index (scalar).
            prev_timestep: Previous timestep index (scalar, or -1 for final).
            sample:       Current noisy sample x_t  [B, C, H, W].
            eta:          DDIM stochasticity (0 = deterministic).

        Returns:
            x_{t-1}  [B, C, H, W].
        """
        alpha_t = self.alphas_cumprod[timestep].to(sample.device)
        alpha_prev = (
            self.alphas_cumprod[prev_timestep].to(sample.device)
            if prev_timestep >= 0
            else torch.tensor(1.0, device=sample.device)
        )

        # ---- 1. Predict x_0 ----
        beta_t = (1.0 - alpha_t).sqrt()
        pred_x0 = (sample - beta_t * model_output) / alpha_t.sqrt().clamp(min=1e-8)

        # ---- 2. Stochastic noise scale σ_t (Song et al. 2021 Eq.16) ----
        if eta > 0:
            sigma_t = (
                eta
                * ((1.0 - alpha_prev) / (1.0 - alpha_t).clamp(min=1e-8)).sqrt()
                * (1.0 - alpha_t / alpha_prev.clamp(min=1e-8)).sqrt()
            )
        else:
            sigma_t = torch.tensor(0.0, device=sample.device)

        # ---- 3. Direction coefficient √(1 − α_{t-1} − σ_t²) ----
        direction_coef = (1.0 - alpha_prev - sigma_t ** 2).clamp(min=0.0).sqrt()

        # ---- 4. DDIM transition ----
        x_prev = alpha_prev.sqrt() * pred_x0 + direction_coef * model_output

        if eta > 0:
            x_prev = x_prev + sigma_t * torch.randn_like(sample)

        return x_prev


# ============================================================================
# Runner  (matches the official evaluation interface)
# ============================================================================

class Runner:
    """
    Competition runner for LightDiffEnhance.

    Usage (evaluation system):
        runner = Runner("model_dir")
        output = runner.infer(input_tensor)       # [-1, 1] → [-1, 1]

    The model_dir should contain:
        config.yaml      – model & inference settings
        your_model.pt    – TorchScript-exported LightweightUNet
    """

    def __init__(self, model_dir: str):
        """
        Args:
            model_dir: Path to the directory containing config.yaml and
                       the exported TorchScript model.
        """
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model_dir = model_dir

        # ---- Load config ----
        self.config = _load_config(model_dir)
        model_cfg = self.config.get("model", {})
        inference_cfg = self.config.get("inference", {})

        # ---- Load exported model ----
        model_file = model_cfg.get("model_file", "your_model.pt")
        model_path = os.path.join(model_dir, model_file)
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Exported model not found: {model_path}. "
                f"Run 'python -m src.export --checkpoint weights/best_model.pth' first."
            )

        self.model = torch.jit.load(model_path, map_location=self.device)
        self.model.eval()

        # Detect model dtype from its parameters (fp16 if exported with --fp16)
        param = next(self.model.parameters())
        self.weight_dtype = param.dtype

        # ---- DDIM scheduler ----
        self.scheduler = DDIMScheduler(
            num_train_timesteps=model_cfg.get("num_train_timesteps", 1000),
            beta_start=model_cfg.get("beta_start", 0.0001),
            beta_end=model_cfg.get("beta_end", 0.02),
        )

        # ---- Inference settings ----
        self.num_inference_steps = inference_cfg.get("num_inference_steps", 4)
        self.eta = inference_cfg.get("eta", 0.0)

        print(f"[LightDiffEnhance Runner] device={self.device}, "
              f"dtype={self.weight_dtype}, steps={self.num_inference_steps}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @torch.no_grad()
    def infer(self, image_tensor: torch.Tensor, prompt: str = "") -> torch.Tensor:
        """
        Enhance a degraded image via conditional DDIM sampling.

        Args:
            image_tensor:  (1, 3, H, W) float tensor in **[-1, 1]** range.
            prompt:        Optional text prompt.  Accepted for interface
                           compatibility; the current LightDiffEnhance model
                           is purely visual and does not use text conditioning.

        Returns:
            (1, 3, H, W) enhanced image in **[-1, 1]**.
        """
        # ---- Range: [-1, 1] → [0, 1] (the UNet operates in [0,1]) ----
        degraded_01 = image_tensor * 0.5 + 0.5
        degraded_01 = degraded_01.to(dtype=self.weight_dtype)

        _, _, h, w = degraded_01.shape

        # Pad to multiples of 64 for the 4-level encoder-decoder
        pad_h = (64 - h % 64) % 64
        pad_w = (64 - w % 64) % 64
        if pad_h > 0 or pad_w > 0:
            degraded_01 = F.pad(degraded_01, (0, pad_w, 0, pad_h), mode="reflect")

        # ---- DDIM reverse process ----
        noisy = torch.randn_like(degraded_01)
        timesteps = self.scheduler.get_timesteps(self.num_inference_steps, self.device)

        for i, t in enumerate(timesteps):
            prev_t = (
                timesteps[i - 1] if i > 0
                else torch.tensor(-1, device=self.device)
            )

            # Concatenate condition with current noisy estimate: (1, 6, H, W)
            model_input = torch.cat([degraded_01, noisy], dim=1)

            # Predict noise ε_θ
            noise_pred = self.model(model_input, t.unsqueeze(0))

            # DDIM step: x_t → x_{t-1}
            noisy = self.scheduler.step(noise_pred, t, prev_t, noisy, eta=self.eta)

        # ---- Remove padding ----
        if pad_h > 0 or pad_w > 0:
            noisy = noisy[:, :, :h, :w]

        # ---- Clamp & convert back: [0, 1] → [-1, 1] ----
        noisy = noisy.clamp(0.0, 1.0)
        output = noisy * 2.0 - 1.0

        # Return in the same dtype as the input
        return output.to(dtype=image_tensor.dtype)

    def benchmark(
        self,
        input_image: torch.Tensor,
        warmup: int = 3,
        repeats: int = 10,
    ) -> dict:
        """
        Benchmark inference latency (milliseconds).

        Args:
            input_image: (1, 3, 512, 512) tensor on the target device.
            warmup:      Number of warm-up runs (not timed).
            repeats:     Number of timed runs.

        Returns:
            Dict with 'mean_ms', 'min_ms', 'max_ms', 'std_ms'.
        """
        # Warmup
        for _ in range(warmup):
            _ = self.infer(input_image)

        # Timed runs
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        times = []
        for _ in range(repeats):
            t_start = time.perf_counter()
            _ = self.infer(input_image)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t_start) * 1000.0)

        mean = sum(times) / len(times)
        std = (sum((t - mean) ** 2 for t in times) / len(times)) ** 0.5

        return {
            "mean_ms": mean,
            "min_ms": min(times),
            "max_ms": max(times),
            "std_ms": std,
        }


# ============================================================================
# Internal helpers
# ============================================================================

def _load_config(model_dir: str) -> dict:
    """Load config.yaml from model_dir, returning {} if absent."""
    cfg_path = os.path.join(model_dir, "config.yaml")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


# ============================================================================
# Standalone test (not used by the competition evaluator)
# ============================================================================

def _load_image_for_test(path: str, device: str) -> torch.Tensor:
    """Load an image, resize to 512×512, return (1,3,512,512) in [-1,1]."""
    from PIL import Image

    img = Image.open(path).convert("RGB")
    img = img.resize((512, 512), Image.LANCZOS)
    arr = np.array(img).astype(np.float32) / 255.0          # [0, 1]
    arr = arr * 2.0 - 1.0                                    # [-1, 1]
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device)


def main():
    parser = argparse.ArgumentParser(
        description="LightDiffEnhance Runner – speed test & single-image demo"
    )
    parser.add_argument(
        "--model_dir", type=str, default="model_dir",
        help="Directory containing config.yaml + your_model.pt.",
    )
    parser.add_argument(
        "--input", type=str, default=None,
        help="Path to a test image (resized to 512×512).",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Save the enhanced output image to this path.",
    )
    parser.add_argument(
        "--benchmark", action="store_true",
        help="Run full benchmark (warmup + timed runs).",
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Device override (cuda, cuda:0, cpu).",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("CSIG-6 Track 2: LightDiffEnhance Runner")
    print("=" * 60)

    # Create runner
    runner = Runner(args.model_dir)
    if args.device:
        runner.device = torch.device(args.device)

    # Prepare input
    if args.input and os.path.exists(args.input):
        input_tensor = _load_image_for_test(args.input, str(runner.device))
        print(f"Loaded input: {args.input}  shape={input_tensor.shape}")
    else:
        # Random input for benchmark-only runs
        input_tensor = torch.randn(1, 3, 512, 512, device=runner.device).clamp(-1, 1)
        print("Using random input (no --input provided)")

    if args.benchmark:
        stats = runner.benchmark(input_tensor)
        print(f"\nBenchmark ({stats['mean_ms']:.1f} ms avg over 10 runs):")
        print(f"  Mean: {stats['mean_ms']:.2f} ms")
        print(f"  Min:  {stats['min_ms']:.2f} ms")
        print(f"  Max:  {stats['max_ms']:.2f} ms")
        print(f"  Std:  {stats['std_ms']:.2f} ms")
    else:
        t_start = time.perf_counter()
        output = runner.infer(input_tensor)
        if runner.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - t_start) * 1000.0
        print(f"\nSingle inference: {elapsed:.2f} ms")
        print(f"Output shape: {output.shape}  range: [{output.min().item():.3f}, {output.max().item():.3f}]")

        if args.output:
            # Save output (convert [-1,1] → image)
            from PIL import Image
            arr = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
            arr = (arr + 1.0) / 2.0  # [-1,1] → [0,1]
            arr = (arr.clip(0, 1) * 255).astype(np.uint8)
            Image.fromarray(arr).save(args.output)
            print(f"Saved output to: {args.output}")

    print("\nDone!")


if __name__ == "__main__":
    main()

"""
Diffusion-based image enhancement pipeline.

Implements the DDIM reverse (sampling) process for conditional image enhancement.
The model receives both the degraded image (condition) and the noisy image,
concatenated channel-wise, and predicts the noise component.
"""

from typing import Optional

import torch
import torch.nn.functional as F

from .utils import setup_logger

logger = setup_logger("Pipeline")


class DiffusionEnhancePipeline:
    """
    DDIM-based conditional diffusion pipeline for image enhancement.

    The degraded image serves as condition throughout the reverse process.
    At each timestep, the degraded image is concatenated with the current
    noisy estimate, and the model predicts the noise to remove.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        num_inference_steps: int = 4,
        eta: float = 0.0,
        device: str = "cuda",
    ):
        """
        Args:
            model: The conditional UNet (LightweightUNet) that predicts noise.
            num_inference_steps: Number of DDIM sampling steps.
            eta: DDIM stochasticity parameter (0 = deterministic DDIM, 1 = DDPM-like).
            device: Target device.
        """
        self.model = model.to(device).eval()
        self.num_inference_steps = num_inference_steps
        self.eta = eta
        self.device = device

        # DDPM noise schedule (linear schedule)
        self.num_train_timesteps = 1000
        self.beta_start = 0.0001
        self.beta_end = 0.02

        # Precompute schedule
        self._setup_schedule()

    def _setup_schedule(self):
        """Compute alpha/beta schedule for DDIM."""
        betas = torch.linspace(
            self.beta_start, self.beta_end, self.num_train_timesteps,
            dtype=torch.float32, device=self.device,
        )
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.final_alpha_cumprod = alphas_cumprod[0]  # ~1.0

    def _get_timestep_sequence(self) -> torch.Tensor:
        """
        Compute DDIM timesteps: evenly spaced indices from T down to 0.
        E.g., for 1000 training steps and 4 inference steps:
        [999, 749, 499, 249] → (after reverse + add 0) → [999, 749, 499, 249, 0]
        """
        step_ratio = self.num_train_timesteps // self.num_inference_steps
        timesteps = (
            torch.arange(0, self.num_inference_steps, device=self.device) * step_ratio
        ).flip(0)
        # Returns: [T-1, ..., step_ratio, 0] but in descending order
        # Actually: [999, 749, 499, 249] for 4 steps with 1000 training steps
        return timesteps.long()

    @torch.no_grad()
    def enhance(
        self,
        degraded_image: torch.Tensor,
        show_progress: bool = True,
    ) -> torch.Tensor:
        """
        Enhance a degraded image using DDIM conditional sampling.

        Args:
            degraded_image: (1, 3, H, W) float tensor in [0,1].
            show_progress: Show progress bar.

        Returns:
            (1, 3, H, W) enhanced image in [0,1].
        """
        self.model.eval()

        _, _, h, w = degraded_image.shape

        # Pad to multiples of 64 if needed (for UNet's 4-level downsampling)
        pad_h = (64 - h % 64) % 64
        pad_w = (64 - w % 64) % 64
        if pad_h > 0 or pad_w > 0:
            degraded_image = F.pad(degraded_image, (0, pad_w, 0, pad_h), mode="reflect")

        # Start from random noise
        noisy = torch.randn_like(degraded_image)

        timesteps = self._get_timestep_sequence()

        iterator = timesteps
        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(timesteps, desc="DDIM sampling", unit="step")

        for i, t in enumerate(iterator):
            # Concatenate condition (degraded) with current noisy image
            model_input = torch.cat([degraded_image, noisy], dim=1)  # (1, 6, H, W)

            # Predict noise
            noise_pred = self.model(model_input, t.unsqueeze(0))

            # DDIM step: compute x_{t-1} from x_t
            noisy = self._ddim_step(noisy, noise_pred, t, timesteps[i - 1] if i > 0 else -1)

        # Remove padding
        if pad_h > 0 or pad_w > 0:
            noisy = noisy[:, :, :h, :w]

        # Clamp to valid range
        noisy = noisy.clamp(0.0, 1.0)

        return noisy

    def _ddim_step(
        self,
        x_t: torch.Tensor,
        noise_pred: torch.Tensor,
        t: torch.Tensor,
        prev_t: torch.Tensor,
    ) -> torch.Tensor:
        """
        Single DDIM reverse step (Song et al., 2021).

        Standard formulation:
          x_{t-1} = √(α_{t-1}) · x̂_0  +  √(1 − α_{t-1} − σ_t²) · ε_θ  +  σ_t · z

        where:
          x̂_0 = (x_t − √(1−α_t) · ε_θ) / √(α_t)
          σ_t = η · √((1−α_{t-1}) / (1−α_t)) · √(1 − α_t/α_{t-1})
          z ∼ N(0, I) when η > 0, otherwise 0

        Args:
            x_t: Current noisy sample (1, C, H, W).
            noise_pred: Model's predicted noise ε_θ (1, C, H, W).
            t: Current timestep index (scalar).
            prev_t: Previous timestep index (scalar, or -1 for the final step).

        Returns:
            x_{t-1}: Sample at the previous timestep.
        """
        alpha_t = self.alphas_cumprod[t]
        alpha_prev = (
            self.alphas_cumprod[prev_t] if prev_t >= 0
            else torch.tensor(1.0, device=self.device)
        )

        # 1. Predict x_0
        beta_t = (1.0 - alpha_t).sqrt()
        pred_x0 = (x_t - beta_t * noise_pred) / alpha_t.sqrt().clamp(min=1e-8)

        # 2. Direction pointing to x_t (deterministic part)
        beta_prev_sq = (1.0 - alpha_prev).clamp(min=0.0)

        if self.eta > 0:
            # σ_t = η · √((1−α_{t-1})/(1−α_t)) · √(1 − α_t/α_{t-1})
            sigma_t = (
                self.eta
                * ((1.0 - alpha_prev) / (1.0 - alpha_t).clamp(min=1e-8)).sqrt()
                * (1.0 - alpha_t / alpha_prev.clamp(min=1e-8)).sqrt()
            )
        else:
            sigma_t = torch.tensor(0.0, device=self.device)

        # Direction coefficient: √(1 − α_{t-1} − σ_t²)
        direction_coef = (beta_prev_sq - sigma_t ** 2).clamp(min=0.0).sqrt()

        # 3. DDIM transition
        x_prev = alpha_prev.sqrt() * pred_x0 + direction_coef * noise_pred

        # 4. Stochastic noise
        if self.eta > 0:
            x_prev = x_prev + sigma_t * torch.randn_like(x_t)

        return x_prev

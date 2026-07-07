"""
Lightweight Conditional UNet for Diffusion-based Image Enhancement.

Architecture:
  - Compact design: ~15M parameters (base_channels=64 vs standard 320)
  - 4-level encoder-decoder with skip connections
  - Self-attention only at bottleneck (32×32 spatial or smaller)
  - Time embedding via sinusoidal encoding + MLP
  - Condition via concatenation: 6-channel input = degraded_img || noisy_img
"""

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ============================================================================
# Time Embedding
# ============================================================================

def get_timestep_embedding(timesteps: torch.Tensor, embedding_dim: int) -> torch.Tensor:
    """
    Sinusoidal timestep embeddings as in "Diffusion Models" / Transformer positional encoding.

    Args:
        timesteps: (B,) long tensor of timestep indices.
        embedding_dim: Output embedding dimension.

    Returns:
        (B, embedding_dim) float tensor.
    """
    half_dim = embedding_dim // 2
    emb_scale = math.log(10000.0) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, device=timesteps.device, dtype=torch.float32) * -emb_scale)
    emb = timesteps.float().unsqueeze(1) * emb.unsqueeze(0)  # (B, half_dim)
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)  # (B, embedding_dim)

    if embedding_dim % 2 == 1:
        emb = F.pad(emb, (0, 1))  # pad to odd dimension if needed

    return emb


class TimeEmbedding(nn.Module):
    """MLP that maps sinusoidal time embedding to a higher-dimensional feature."""

    def __init__(self, embedding_dim: int, hidden_dim: int):
        super().__init__()
        self.linear1 = nn.Linear(embedding_dim, hidden_dim)
        self.silu = nn.SiLU()
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        emb = get_timestep_embedding(timesteps, self.linear1.in_features)
        emb = self.linear1(emb)
        emb = self.silu(emb)
        emb = self.linear2(emb)
        return emb


# ============================================================================
# Residual Block
# ============================================================================

class ResBlock(nn.Module):
    """
    Residual block with time embedding injection.
    GroupNorm → SiLU → Conv → +time_proj → GroupNorm → SiLU → Conv → +residual.
    """

    def __init__(self, channels: int, time_emb_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups=min(32, channels), num_channels=channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_emb_dim, channels)
        self.norm2 = nn.GroupNorm(num_groups=min(32, channels), num_channels=channels)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        residual = x

        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)

        # Inject time embedding: add channel-wise bias
        h = h + self.time_proj(F.silu(time_emb)).unsqueeze(-1).unsqueeze(-1)

        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)

        return h + residual


# ============================================================================
# Self-Attention Block
# ============================================================================

class AttentionBlock(nn.Module):
    """
    Multi-head self-attention with residual connection.
    GroupNorm → QKV projection → Attention → output projection → +residual.
    """

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.norm = nn.GroupNorm(num_groups=min(32, channels), num_channels=channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        b, c, h, w = x.shape

        x_norm = self.norm(x)
        qkv = self.qkv(x_norm)  # (B, 3C, H, W)
        q, k, v = torch.chunk(qkv, 3, dim=1)

        # (B, C, H, W) → (B, heads, head_dim, HW)
        q = rearrange(q, "b (n d) h w -> b n d (h w)", n=self.num_heads)
        k = rearrange(k, "b (n d) h w -> b n d (h w)", n=self.num_heads)
        v = rearrange(v, "b (n d) h w -> b n d (h w)", n=self.num_heads)

        scale = self.head_dim ** -0.5
        attn = torch.softmax(torch.einsum("b n d i, b n d j -> b n i j", q, k) * scale, dim=-1)
        out = torch.einsum("b n i j, b n d j -> b n d i", attn, v)
        out = rearrange(out, "b n d (h w) -> b (n d) h w", h=h, w=w)

        out = self.proj_out(out)
        return out + residual


# ============================================================================
# Downsample / Upsample
# ============================================================================

class Downsample(nn.Module):
    """Strided convolution for 2× downsampling, with optional channel change."""

    def __init__(self, in_channels: int, out_channels: int = None):
        super().__init__()
        out_channels = out_channels or in_channels
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """Nearest-neighbor upsampling followed by convolution for 2× upsampling."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


# ============================================================================
# Lightweight UNet
# ============================================================================

class LightweightUNet(nn.Module):
    """
    Compact conditional UNet for diffusion-based image enhancement.

    The degraded image is concatenated with the noisy image as a 6-channel input,
    providing the condition signal that guides the denoising process.

    Architecture:
      - Input:   (B, 6, H, W)
      - Encoder: 4 levels with [C, 2C, 4C, 4C] channels (C=model_channels)
      - Bottleneck: 2× ResBlock + Attention
      - Decoder: 4 levels with skip connections from encoder
      - Output:  (B, 3, H, W)
    """

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 3,
        model_channels: int = 64,
        channel_mult: List[int] = None,
        num_res_blocks: int = 2,
        attention_resolutions: List[int] = None,
        dropout: float = 0.0,
        num_train_timesteps: int = 1000,
    ):
        super().__init__()

        if channel_mult is None:
            channel_mult = [1, 2, 4, 4]
        if attention_resolutions is None:
            attention_resolutions = [16]

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.model_channels = model_channels
        self.channel_mult = channel_mult
        self.num_res_blocks = num_res_blocks
        self.num_levels = len(channel_mult)

        # Time embedding
        time_emb_dim = model_channels * 4
        self.time_embed = TimeEmbedding(embedding_dim=model_channels, hidden_dim=time_emb_dim)

        # ---- Input projection ----
        self.input_conv = nn.Conv2d(in_channels, model_channels, kernel_size=3, padding=1)

        # ---- Encoder (down-sampling path) ----
        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        channels_at_levels = []

        for level_idx, mult in enumerate(channel_mult):
            level_channels = model_channels * mult

            # ResBlocks at this level (preserve channels internally)
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(ResBlock(level_channels, time_emb_dim, dropout))
            self.down_blocks.append(blocks)
            channels_at_levels.append(level_channels)

            # Downsample: stride-2 + channel transition to next level
            if level_idx < self.num_levels - 1:
                next_level_channels = model_channels * channel_mult[level_idx + 1]
                self.down_samples.append(Downsample(level_channels, next_level_channels))
            else:
                self.down_samples.append(nn.Identity())

        # ---- Bottleneck ----
        spatial_bottleneck = 64  # Will be 64×64 for 512×512 input after 3× downsampling
        self.mid_blocks = nn.ModuleList([
            ResBlock(current_channels, time_emb_dim, dropout),
            AttentionBlock(current_channels) if spatial_bottleneck in attention_resolutions else nn.Identity(),
            ResBlock(current_channels, time_emb_dim, dropout),
        ])

        # ---- Decoder (up-sampling path) ----
        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()

        for level_idx in reversed(range(self.num_levels)):
            out_channels_level = model_channels * channel_mult[level_idx]

            # Upsample
            if level_idx < self.num_levels - 1:
                self.up_samples.append(Upsample(current_channels))
            else:
                self.up_samples.append(nn.Identity())

            # ResBlocks. The first block processes the concatenated skip features;
            # subsequent blocks operate on the projected output.
            blocks = nn.ModuleList()
            for block_idx in range(num_res_blocks + 1):
                in_ch = current_channels + channels_at_levels[level_idx] if block_idx == 0 else out_channels_level
                blocks.append(ResBlock(in_ch, time_emb_dim, dropout))
                current_channels = out_channels_level
            self.up_blocks.append(blocks)

        # ---- Output ----
        self.output_norm = nn.GroupNorm(num_groups=min(32, current_channels), num_channels=current_channels)
        self.output_conv = nn.Conv2d(current_channels, out_channels, kernel_size=3, padding=1)

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights with standard diffusion model scheme."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GroupNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        # Zero-initialize the final output convolution
        nn.init.zeros_(self.output_conv.weight)
        if self.output_conv.bias is not None:
            nn.init.zeros_(self.output_conv.bias)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Predict the noise component given a noisy image and the current timestep.

        The degraded image is already concatenated into `x` as additional channels.
        (B, in_channels, H, W) → (B, out_channels, H, W)

        Args:
            x: (B, in_channels, H, W) concatenated [degraded, noisy] image.
            timesteps: (B,) long tensor, diffusion timestep indices.

        Returns:
            (B, out_channels, H, W) predicted noise.
        """
        time_emb = self.time_embed(timesteps)  # (B, time_emb_dim)

        # Input projection
        h = self.input_conv(x)

        # Encoder: store features for skip connections
        skip_features = []
        for level_idx in range(self.num_levels):
            for block in self.down_blocks[level_idx]:
                h = block(h, time_emb)
            skip_features.append(h)
            h = self.down_samples[level_idx](h)

        # Bottleneck
        for mid_block in self.mid_blocks:
            if isinstance(mid_block, ResBlock):
                h = mid_block(h, time_emb)
            elif isinstance(mid_block, AttentionBlock):
                h = mid_block(h)
            # nn.Identity: pass through

        # Decoder with skip connections
        for level_idx in range(self.num_levels):
            h = self.up_samples[level_idx](h)

            skip = skip_features[self.num_levels - 1 - level_idx]

            # Match spatial dimensions (handle odd-sized inputs)
            if h.shape[2:] != skip.shape[2:]:
                h = F.interpolate(h, size=skip.shape[2:], mode="nearest")

            h = torch.cat([h, skip], dim=1)  # Concatenate skip features

            for block in self.up_blocks[level_idx]:
                h = block(h, time_emb)

        # Output
        h = self.output_norm(h)
        h = F.silu(h)
        h = self.output_conv(h)

        return h

    def get_parameter_count(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

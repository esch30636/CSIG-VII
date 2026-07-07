"""
Tile-based processing for 4K images.

Handles splitting large images into overlapping tiles, processing each tile
through the diffusion pipeline, and blending them back together with
feathered edges to eliminate visible seams.
"""

import math
from typing import Callable, Optional, Tuple

import torch
import torch.nn.functional as F


class TileProcessor:
    """
    Splits large images into overlapping tiles, processes each one,
    and blends results with linear feathering in overlap regions.
    """

    def __init__(
        self,
        tile_size: int = 512,
        tile_overlap: int = 64,
        device: str = "cuda",
    ):
        """
        Args:
            tile_size: Size of each square tile in pixels.
            tile_overlap: Overlap between adjacent tiles (pixels).
            device: Target device for tensor operations.
        """
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.effective_size = tile_size - tile_overlap  # stride for tiling
        self.device = device

        # Precompute blending weights (cached per tile size)
        self._blend_weights: Optional[torch.Tensor] = None

    def _get_blend_weights(self) -> torch.Tensor:
        """
        Create a 2D weight map for blending tiles.
        Linear ramp from 0 at edges to 1 in the center (non-overlapping) region.
        """
        if self._blend_weights is not None:
            return self._blend_weights

        size = self.tile_size
        overlap = self.tile_overlap

        # Create linear ramp
        ramp = torch.linspace(0.0, 1.0, overlap, device=self.device)
        flat = torch.ones(size - 2 * overlap, device=self.device)

        # 1D weight profile: [0..ramp, 1..1, ramp..0]
        weight_1d = torch.cat([ramp, flat, ramp.flip(0)])

        # 2D weight map as outer product
        weight_2d = weight_1d.unsqueeze(1) * weight_1d.unsqueeze(0)  # (size, size)

        # Expand for RGB channels: (1, 1, H, W)
        self._blend_weights = weight_2d.unsqueeze(0).unsqueeze(0)
        return self._blend_weights

    def _get_tile_positions(self, h: int, w: int) -> list:
        """
        Compute (y_start, x_start) positions for all tiles covering an H×W image.

        Args:
            h: Image height.
            w: Image width.

        Returns:
            List of (y, x) top-left coordinates.
        """
        positions = []
        y_positions = self._get_axis_positions(h)
        x_positions = self._get_axis_positions(w)

        for y in y_positions:
            for x in x_positions:
                positions.append((y, x))
        return positions

    def _get_axis_positions(self, total_length: int) -> list:
        """Compute tile start positions along one axis."""
        if total_length <= self.tile_size:
            return [0]

        positions = []
        stride = self.effective_size
        for i in range(0, total_length - self.tile_overlap, stride):
            pos = min(i, total_length - self.tile_size)
            if not positions or pos > positions[-1]:
                positions.append(max(0, pos))
        return positions

    def process(
        self,
        image: torch.Tensor,
        process_fn: Callable[[torch.Tensor], torch.Tensor],
        show_progress: bool = True,
    ) -> torch.Tensor:
        """
        Split image into tiles, process each, and blend results.

        Args:
            image: (1, 3, H, W) float tensor in [0,1] on target device.
            process_fn: Function that takes a (1, 3, H, W) tile and
                        returns a (1, 3, H, W) enhanced tile.
            show_progress: Whether to show a progress bar via tqdm.

        Returns:
            (1, 3, H, W) blended enhanced image.
        """
        _, _, h, w = image.shape

        # Small image: process directly
        if h <= self.tile_size and w <= self.tile_size:
            return process_fn(image)

        # Large image: tile, process, blend
        positions = self._get_tile_positions(h, w)
        weights = self._get_blend_weights()  # (1, 1, tile_size, tile_size)

        # Accumulation buffers
        output = torch.zeros(1, 3, h, w, device=self.device, dtype=image.dtype)
        weight_sum = torch.zeros(1, 1, h, w, device=self.device, dtype=image.dtype)

        iterator = positions
        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(positions, desc="Processing tiles", unit="tile")

        for y, x in iterator:
            # Extract tile
            tile = image[:, :, y:y + self.tile_size, x:x + self.tile_size]

            # Pad if tile is smaller than tile_size (edge case)
            ph = self.tile_size - tile.shape[2]
            pw = self.tile_size - tile.shape[3]
            if ph > 0 or pw > 0:
                tile = F.pad(tile, (0, pw, 0, ph), mode="reflect")

            # Process tile
            enhanced_tile = process_fn(tile)  # (1, 3, tile_size, tile_size)

            # Apply blending weights
            w = weights[:, :, :enhanced_tile.shape[2], :enhanced_tile.shape[3]]
            weighted_tile = enhanced_tile * w

            # Place in output buffer
            tile_h = min(self.tile_size, h - y)
            tile_w = min(self.tile_size, w - x)

            output[:, :, y:y + tile_h, x:x + tile_w] += weighted_tile[:, :, :tile_h, :tile_w]
            weight_sum[:, :, y:y + tile_h, x:x + tile_w] += w[:, :, :tile_h, :tile_w]

        # Normalize by weight sum (avoid division by zero)
        weight_sum = weight_sum.clamp(min=1e-8)
        output = output / weight_sum
        output = output.clamp(0.0, 1.0)

        return output

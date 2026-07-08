"""
[已废弃 DEPRECATED] 本模块已被官方 DiffBIR 的原生分块取代（diffbir/utils/tilevae
+ common.gaussian_weights），不再使用。新流程见 run.py。

分块处理器：针对4K分辨率图像的重叠分块推理与无缝拼接。

核心思想：
- 将4K大图切分为多个512×512（可配置）的小块
- 每个小块独立送入扩散模型进行增强
- 通过重叠区域和加权融合实现无缝拼接
- 分块减少显存占用，使扩散模型能够处理任意分辨率
"""

import logging
from typing import Callable, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


class TileProcessor:
    """
    图像分块处理器。

    负责将大图切分为重叠小块、逐块调用增强函数，并融合结果。
    """

    def __init__(
        self,
        tile_size: int = 512,
        tile_overlap: int = 64,
        batch_size: int = 1,
        device: str = "cuda",
    ):
        """
        Args:
            tile_size: 分块大小（像素）
            tile_overlap: 块间重叠像素
            batch_size: 同时处理的块数（显存不足时保持1）
            device: 推理设备
        """
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.batch_size = batch_size
        self.device = device

        # 确保 tile 大小能被 64 整除（扩散模型 VAE 需要）
        if tile_size % 64 != 0:
            new_size = ((tile_size // 64) + 1) * 64
            logger.warning(
                f"tile_size {tile_size} not divisible by 64, adjusting to {new_size}"
            )
            self.tile_size = new_size

        logger.info(
            f"TileProcessor: size={self.tile_size}, overlap={self.tile_overlap}, "
            f"batch={self.batch_size}"
        )

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def process(
        self,
        img: np.ndarray,
        enhance_fn: Callable[[torch.Tensor], torch.Tensor],
        enable_color_correction: bool = True,
    ) -> np.ndarray:
        """
        对输入图像进行分块增强处理。

        Args:
            img: 输入图像 (H, W, 3) uint8 RGB
            enhance_fn: 增强函数，签名为 fn(tensor) -> tensor
                        输入输出均为 (1, 3, H, W) float32 [-1,1] 的 GPU tensor
            enable_color_correction: 是否在分块融合时做局部色彩校正

        Returns:
            np.ndarray: 增强后图像 (H, W, 3) uint8 RGB
        """
        h, w = img.shape[:2]

        # 小于 tile_size 的图像直接处理
        if h <= self.tile_size and w <= self.tile_size:
            logger.debug(f"Image {w}x{h} smaller than tile, processing directly")
            return self._process_full(img, enhance_fn)

        # 生成瓦片坐标
        tiles = self._generate_tiles(h, w)
        logger.info(f"Processing {len(tiles)} tiles for {w}x{h} image")

        # 构建输出累加器和权重累加器（用于加权融合）
        output = np.zeros((h, w, 3), dtype=np.float64)
        weight = np.zeros((h, w), dtype=np.float64)

        for idx, (y1, y2, x1, x2) in enumerate(tiles):
            tile = img[y1:y2, x1:x2]

            # 转换 tile 为 tensor
            tile_tensor = self._img_to_tensor(tile)

            # 调用增强函数
            with torch.no_grad():
                enhanced_tensor = enhance_fn(tile_tensor)

            # 转回 numpy
            enhanced_tile = self._tensor_to_img(enhanced_tensor)

            if enable_color_correction:
                enhanced_tile = self._local_color_correction(enhanced_tile, tile)

            # 生成融合权重（高斯窗口，边界处权重较低）
            w_map = self._gaussian_weight_map(tile.shape[0], tile.shape[1])

            output[y1:y2, x1:x2] += enhanced_tile.astype(np.float64) * w_map
            weight[y1:y2, x1:x2] += w_map

            if (idx + 1) % 10 == 0 or idx == len(tiles) - 1:
                logger.debug(f"Tile {idx + 1}/{len(tiles)} done")

        # 归一化
        weight = np.maximum(weight, 1e-8)
        output = output / weight[:, :, np.newaxis]
        output = np.clip(output, 0, 255).astype(np.uint8)

        return output

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _generate_tiles(self, h: int, w: int) -> list:
        """生成重叠瓦片的 (y1, y2, x1, x2) 坐标列表。"""
        tiles = []
        stride = self.tile_size - self.tile_overlap

        y_starts = list(range(0, h, stride))
        x_starts = list(range(0, w, stride))

        for ys in y_starts:
            for xs in x_starts:
                ye = min(ys + self.tile_size, h)
                xe = min(xs + self.tile_size, w)

                # 边界对齐：确保最后一块与图像边缘对齐
                ys_adj = max(0, ye - self.tile_size) if ye == h else ys
                xs_adj = max(0, xe - self.tile_size) if xe == w else xs

                tiles.append((ys_adj, ye, xs_adj, xe))

        return tiles

    def _img_to_tensor(self, img: np.ndarray) -> torch.Tensor:
        """numpy uint8 RGB -> float32 [-1,1] GPU tensor (1,3,H,W)。"""
        tensor = torch.from_numpy(img.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(self.device) / 127.5 - 1.0
        return tensor

    def _tensor_to_img(self, tensor: torch.Tensor) -> np.ndarray:
        """float32 tensor (1,3,H,W) [-1,1] -> numpy uint8 RGB (H,W,3)。"""
        img = tensor.squeeze(0).clamp(-1, 1)
        img = (img + 1.0) * 127.5
        img = img.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        return img

    def _process_full(
        self,
        img: np.ndarray,
        enhance_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> np.ndarray:
        """小图直接处理（不分块）。"""
        tensor = self._img_to_tensor(img)
        with torch.no_grad():
            enhanced = enhance_fn(tensor)
        return self._tensor_to_img(enhanced)

    def _gaussian_weight_map(self, h: int, w: int) -> np.ndarray:
        """
        生成二维高斯权重图，用于重叠区域融合。
        中心权重最高，向边缘逐渐衰减。
        """
        sigma_x = w / 3.0
        sigma_y = h / 3.0

        y = np.arange(h)
        x = np.arange(w)
        yy, xx = np.meshgrid(y, x, indexing="ij")

        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        gauss = np.exp(
            -((xx - cx) ** 2) / (2 * sigma_x ** 2)
            - ((yy - cy) ** 2) / (2 * sigma_y ** 2)
        )
        return gauss[:, :, np.newaxis]

    def _local_color_correction(
        self, enhanced: np.ndarray, original: np.ndarray
    ) -> np.ndarray:
        """
        局部色彩校正：保持增强纹理细节的同时纠正色偏。
        通过匹配原始块的颜色均值和标准差来实现。
        """
        enhanced_f = enhanced.astype(np.float32)
        original_f = original.astype(np.float32)

        result = np.zeros_like(enhanced_f)
        for c in range(3):
            e_chan = enhanced_f[:, :, c]
            o_chan = original_f[:, :, c]

            e_mean, e_std = e_chan.mean(), e_chan.std()
            o_mean, o_std = o_chan.mean(), o_chan.std()

            if e_std > 1e-8:
                result[:, :, c] = (e_chan - e_mean) * (o_std / e_std) + o_mean
            else:
                result[:, :, c] = e_chan

        return np.clip(result, 0, 255).astype(np.uint8)

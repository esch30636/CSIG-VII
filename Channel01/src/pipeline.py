"""
[已废弃 DEPRECATED] 本模块（diffusers 骨架）已被官方 DiffBIR 集成取代，不再使用。
新流程见 run.py。保留仅为记录早期方案。

图像增强流水线：将 Stage 1（退化去除）和 Stage 2（扩散增强）串联，
配合分块处理器完成4K图像的全流程增强。
"""

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .model_loader import DiffusionEnhancer, SwinIRRestorer
from .tile_processor import TileProcessor
from .utils import (
    imread_uint,
    imwrite,
    wavelet_color_correction,
    pad_to_multiple,
    crop_to_original,
)

logger = logging.getLogger(__name__)


class EnhancementPipeline:
    """
    Diffusion-based 图像增强流水线。

    两阶段架构:
      1. Stage 1 (SwinIR):  退化去除 → 低频恢复
      2. Stage 2 (Diffusion): SD + ControlNet → 高频细节生成

    支持:
      - 4K 分块处理
      - 色彩校正
      - 进度回调
    """

    def __init__(
        self,
        enhancer: DiffusionEnhancer,
        stage1: Optional[SwinIRRestorer] = None,
        tile_processor: Optional[TileProcessor] = None,
        seed: int = 42,
        jpg_quality: int = 95,
    ):
        """
        Args:
            enhancer: 扩散增强模型（Stage 2）
            stage1: 退化去除模型（Stage 1），None 则跳过
            tile_processor: 分块处理器，None 则创建默认
            seed: 随机种子
            jpg_quality: JPEG 输出质量
        """
        self.enhancer = enhancer
        self.stage1 = stage1
        self.tile_processor = tile_processor or TileProcessor()
        self.seed = seed
        self.jpg_quality = jpg_quality

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def enhance_image(
        self,
        input_path: str,
        output_path: str,
        num_inference_steps: int = 50,
        guidance_scale: float = 1.0,
        strength: float = 0.3,
        enable_stage1: bool = True,
        enable_color_correction: bool = True,
    ) -> None:
        """
        增强单张图像并保存。

        Args:
            input_path: 输入图像路径
            output_path: 输出图像路径
            num_inference_steps: DDIM 采样步数
            guidance_scale: CFG 引导尺度
            strength: 增强强度
            enable_stage1: 是否启用 SwinIR 前处理
            enable_color_correction: 是否启用色彩校正
        """
        start_time = time.time()

        logger.info(f"Processing: {input_path}")
        logger.info(
            f"  steps={num_inference_steps}, strength={strength}, "
            f"stage1={enable_stage1}, color_corr={enable_color_correction}"
        )

        # 1. 读取图像
        img_uint8 = imread_uint(input_path)
        h_orig, w_orig = img_uint8.shape[:2]
        logger.info(f"  Original size: {w_orig}x{h_orig}")

        # 2. 填充至64的整数倍（VAE 需要）
        img_padded, original_size = pad_to_multiple(img_uint8, multiple=64)

        # 3. 构建增强函数（闭包，封装 diffusion 推理逻辑）
        def enhance_fn(tile_tensor: torch.Tensor) -> torch.Tensor:
            """tile_tensor: (1,3,H,W) [-1,1] -> enhanced: (1,3,H,W) [-1,1]"""
            return self._enhance_tile(
                tile_tensor,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                strength=strength,
                enable_stage1=enable_stage1,
            )

        # 4. 分块处理
        img_rgb = img_padded  # BGR from cv2
        enhanced_rgb = self.tile_processor.process(
            img_rgb, enhance_fn, enable_color_correction=False
        )

        # 5. 裁剪回原始尺寸
        enhanced_rgb = crop_to_original(enhanced_rgb, original_size)

        # 6. 可选：全局色彩校正
        if enable_color_correction:
            enhanced_rgb = self._global_color_correction(enhanced_rgb, img_uint8)

        # 7. 保存
        imwrite(output_path, enhanced_rgb, jpg_quality=self.jpg_quality)

        elapsed = time.time() - start_time
        logger.info(f"  Done in {elapsed:.1f}s -> {output_path}")

    def enhance_batch(
        self,
        input_dir: str,
        output_dir: str,
        **kwargs,
    ) -> None:
        """
        批量处理目录中所有图像。

        Args:
            input_dir: 输入图像目录
            output_dir: 输出目录
            **kwargs: 传递给 enhance_image 的参数
        """
        from .utils import collect_image_paths, ensure_output_dir

        ensure_output_dir(output_dir)
        paths = collect_image_paths(input_dir)

        if not paths:
            logger.warning(f"No images found in {input_dir}")
            return

        logger.info(f"Batch processing {len(paths)} images")
        total_start = time.time()

        for i, img_path in enumerate(paths, 1):
            name = img_path.stem
            out_path = str(Path(output_dir) / f"{name}.jpg")

            logger.info(f"[{i}/{len(paths)}] {img_path.name}")
            try:
                self.enhance_image(str(img_path), out_path, **kwargs)
            except Exception as e:
                logger.error(f"Failed to process {img_path}: {e}", exc_info=True)

        total_elapsed = time.time() - total_start
        logger.info(
            f"Batch complete: {len(paths)} images in {total_elapsed:.1f}s "
            f"({total_elapsed / len(paths):.1f}s avg)"
        )

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _enhance_tile(
        self,
        tile_tensor: torch.Tensor,
        num_inference_steps: int,
        guidance_scale: float,
        strength: float,
        enable_stage1: bool,
    ) -> torch.Tensor:
        """
        对单个 tile 执行完整的 Stage 1 + Stage 2 增强。

        Args:
            tile_tensor: (1,3,H,W) float32 [-1,1] GPU
            其余同 enhance_image

        Returns:
            torch.Tensor: (1,3,H,W) float32 [-1,1] GPU
        """
        condition = tile_tensor

        # Stage 1: 退化去除
        if enable_stage1 and self.stage1 is not None:
            # [-1,1] -> [0,1] (SwinIR 输入范围)
            condition_01 = (tile_tensor + 1.0) / 2.0
            stage1_out = self.stage1.forward(condition_01)
            # [0,1] -> [-1,1]
            condition = stage1_out * 2.0 - 1.0

        # Stage 2: 扩散增强
        enhanced = self.enhancer.forward(
            condition_img=condition,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            strength=strength,
            seed=self.seed,
        )

        return enhanced

    def _global_color_correction(
        self,
        enhanced: np.ndarray,
        original: np.ndarray,
    ) -> np.ndarray:
        """
        全局色彩校正：使用小波融合保持原始色彩基调。

        Args:
            enhanced: 增强后的 HWC uint8 RGB
            original: 原始输入 HWC uint8 RGB

        Returns:
            np.ndarray: 色彩校正后的 HWC uint8 RGB
        """
        enhanced_f = enhanced.astype(np.float32) / 255.0
        original_f = original.astype(np.float32) / 255.0

        corrected = wavelet_color_correction(enhanced_f, original_f)

        return (corrected * 255).clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 工厂函数
# ---------------------------------------------------------------------------

def create_pipeline(
    config: dict,
    device: str = "cuda",
) -> EnhancementPipeline:
    """
    从配置文件创建完整的增强流水线。

    Args:
        config: 配置字典
        device: 推理设备

    Returns:
        EnhancementPipeline
    """
    model_cfg = config.get("model", {})
    tiling_cfg = config.get("tiling", {})
    inference_cfg = config.get("inference", {})

    # 创建 Stage 2 (Diffusion Enhancer)
    enhancer = DiffusionEnhancer(
        sd_model_id=model_cfg.get("diffbir", {}).get("stage2", {}).get(
            "sd_version", "stabilityai/stable-diffusion-2-1-base"
        ),
        controlnet_path=model_cfg.get("diffbir", {}).get("stage2", {}).get(
            "controlnet_path", None
        ),
        device=device,
        torch_dtype=(
            torch.float16 if model_cfg.get("precision") == "fp16" else torch.float32
        ),
    )

    # 创建 Stage 1 (SwinIR Restorer) - 可选
    stage1_cfg = model_cfg.get("diffbir", {}).get("stage1", {})
    stage1 = None
    if stage1_cfg:
        try:
            stage1 = SwinIRRestorer(
                model_path=stage1_cfg.get(
                    "model_path", "weights/stage1/general_swinir_v1.pth"
                ),
                device=device,
            )
            stage1.load()
        except Exception as e:
            logger.warning(f"Stage 1 loading failed, skipping: {e}")
            stage1 = None

    # 创建 Tile Processor
    tile_processor = TileProcessor(
        tile_size=tiling_cfg.get("tile_size", 512),
        tile_overlap=tiling_cfg.get("tile_overlap", 64),
        batch_size=tiling_cfg.get("batch_size", 1),
        device=device,
    )

    # 创建 Pipeline
    pipeline = EnhancementPipeline(
        enhancer=enhancer,
        stage1=stage1,
        tile_processor=tile_processor,
        seed=inference_cfg.get("seed", 42),
        jpg_quality=inference_cfg.get("jpg_quality", 95),
    )

    return pipeline

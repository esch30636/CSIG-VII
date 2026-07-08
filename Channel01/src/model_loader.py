"""
[已废弃 DEPRECATED] 本模块（diffusers 骨架）已被官方 DiffBIR 集成取代，不再使用。
新流程见 run.py（subprocess 调用 third_party/DiffBIR/inference.py）。
保留仅为记录早期方案。原因：diffusers 的 ControlNetModel/img2img 无法加载
原版 LDM 格式的真实 DiffBIR 权重（.pth/.ckpt）。

模型加载模块：加载/下载 DiffBIR 预训练权重，构建扩散增强流水线。

模型架构：
  Stage 1: SwinIR 退化去除网络 → 低频恢复
  Stage 2: Stable Diffusion 2.1 + ControlNet → 高频细节生成

下载来源：HuggingFace Hub / 官方 GitHub Release
"""

import logging
import os
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# HuggingFace 仓库信息
# ---------------------------------------------------------------------------

DIFFBIR_REPO = "lixiang/diffbir"  # DiffBIR 官方 HF 仓库

STAGE1_FILES = {
    "general_swinir_v1.pth": "weights/stage1/general_swinir_v1.pth",
}

STAGE2_FILES = {
    "diffbir_v2_controlnet.pth": "weights/stage2/controlnet.pth",
}


# ---------------------------------------------------------------------------
# SwinIR Stage 1（简化实现）
# ---------------------------------------------------------------------------

class SwinIRRestorer(nn.Module):
    """
    SwinIR-based 退化去除网络（Stage 1）。

    使用 Swin Transformer 对输入图像进行初步去模糊/去噪处理，
    输出低频恢复后的清洁图像，作为 Stage 2 扩散模型的条件输入。

    注：完整 SwinIR 实现见 basicsr 库，此处为简化包装类。
    实际使用时从 basicsr 加载预训练模型。
    """

    def __init__(self, model_path: str, device: str = "cuda"):
        super().__init__()
        self.model_path = model_path
        self.device = device
        self.model: Optional[nn.Module] = None

    def load(self) -> None:
        """加载 SwinIR 预训练权重。"""
        if not os.path.exists(self.model_path):
            logger.info(f"Downloading SwinIR weights to {self.model_path}")
            self._download_stage1()

        # 使用 basicsr 加载 SwinIR
        try:
            from basicsr.archs.swinir_arch import SwinIR

            self.model = SwinIR(
                upscale=1,
                img_size=64,
                window_size=8,
                img_range=1.0,
                depths=[6, 6, 6, 6, 6, 6],
                embed_dim=180,
                num_heads=[6, 6, 6, 6, 6, 6],
                mlp_ratio=2,
                upsampler="",
                resi_connection="1conv",
            )
            state_dict = torch.load(self.model_path, map_location="cpu")
            if "params" in state_dict:
                state_dict = state_dict["params"]
            self.model.load_state_dict(state_dict, strict=True)
            self.model.to(self.device)
            self.model.eval()
            logger.info("SwinIR model loaded successfully")
        except ImportError:
            logger.error(
                "basicsr not installed. Please install: pip install basicsr"
            )
            raise

    def _download_stage1(self) -> None:
        """下载 Stage 1 权重。"""
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        try:
            hf_hub_download(
                repo_id=DIFFBIR_REPO,
                filename="general_swinir_v1.pth",
                local_dir=os.path.dirname(os.path.dirname(self.model_path)),
                local_dir_use_symlinks=False,
            )
        except Exception:
            logger.warning(
                "HF download failed. Download manually from: "
                "https://github.com/XPixelGroup/DiffBIR/releases"
            )

    @torch.no_grad()
    def forward(self, img_tensor: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img_tensor: (1, 3, H, W) float32, range [0, 1]

        Returns:
            torch.Tensor: (1, 3, H, W) float32, range [0, 1]
        """
        if self.model is None:
            self.load()

        h, w = img_tensor.shape[2:]

        # 填充至 window_size 的整数倍（SwinIR 要求）
        window_size = 8
        pad_h = (window_size - h % window_size) % window_size
        pad_w = (window_size - w % window_size) % window_size

        if pad_h > 0 or pad_w > 0:
            img_tensor = torch.nn.functional.pad(
                img_tensor, (0, pad_w, 0, pad_h), mode="reflect"
            )

        output = self.model(img_tensor)

        if pad_h > 0 or pad_w > 0:
            output = output[:, :, :h, :w]

        return output


# ---------------------------------------------------------------------------
# Stable Diffusion Stage 2（基于 diffusers）
# ---------------------------------------------------------------------------

class DiffusionEnhancer(nn.Module):
    """
    基于 Stable Diffusion + ControlNet 的扩散增强网络（Stage 2）。

    以 Stage 1 输出作为条件，利用扩散模型进行细节纹理生成。
    通过调节 guidance_scale 和 strength 控制增强程度。
    """

    def __init__(
        self,
        sd_model_id: str = "stabilityai/stable-diffusion-2-1-base",
        controlnet_path: Optional[str] = None,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        self.sd_model_id = sd_model_id
        self.controlnet_path = controlnet_path
        self.device = device
        self.torch_dtype = torch_dtype
        self.pipe = None

    def load(
        self,
        num_inference_steps: int = 50,
        guidance_scale: float = 1.0,
    ) -> None:
        """
        加载 Stable Diffusion + ControlNet 流水线。

        优先加载 ControlNet + SD Unet 进行条件增强。
        如果 ControlNet 不可用，回退到 img2img 模式。
        """
        from diffusers import (
            StableDiffusionControlNetPipeline,
            ControlNetModel,
            StableDiffusionImg2ImgPipeline,
        )

        logger.info(f"Loading SD model from {self.sd_model_id}")

        # 尝试加载 ControlNet
        controlnet = None
        if self.controlnet_path and os.path.exists(self.controlnet_path):
            logger.info(f"Loading ControlNet from {self.controlnet_path}")
            controlnet = ControlNetModel.from_pretrained(
                self.controlnet_path,
                torch_dtype=self.torch_dtype,
                use_safetensors=True,
            )

        if controlnet is not None:
            self.pipe = StableDiffusionControlNetPipeline.from_pretrained(
                self.sd_model_id,
                controlnet=controlnet,
                torch_dtype=self.torch_dtype,
                use_safetensors=True,
                variant="fp16",
            )
            logger.info("Using ControlNet-based SD pipeline")
        else:
            logger.warning(
                "ControlNet not found, falling back to img2img pipeline"
            )
            self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                self.sd_model_id,
                torch_dtype=self.torch_dtype,
                use_safetensors=True,
                variant="fp16",
            )

        # 优化配置
        self.pipe.to(self.device)
        self.pipe.safety_checker = None  # 不使用安全检查器（加速推理）

        # 启用显存优化
        if self.device != "cpu":
            self.pipe.enable_vae_tiling()
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                logger.warning("xformers not available, using default attention")
            try:
                self.pipe.enable_model_cpu_offload()
            except Exception:
                logger.debug("CPU offload not enabled")

        logger.info("SD pipeline loaded and optimized")

    @torch.no_grad()
    def forward(
        self,
        condition_img: torch.Tensor,
        num_inference_steps: int = 50,
        guidance_scale: float = 1.0,
        strength: float = 0.3,
        seed: int = 42,
    ) -> torch.Tensor:
        """
        扩散模型增强前向推理。

        Args:
            condition_img: (1, 3, H, W) float32 [-1,1]，Stage 1 输出的条件图像
            num_inference_steps: DDIM 采样步数
            guidance_scale: 分类器自由引导尺度（1.0 为无条件）
            strength: 增强强度（0~1），越小越接近原图，越大越"自由生成"
            seed: 随机种子

        Returns:
            torch.Tensor: (1, 3, H, W) float32 [-1,1]，增强后的图像
        """
        if self.pipe is None:
            self.load(num_inference_steps, guidance_scale)

        import PIL.Image
        import numpy as np

        # Tensor -> PIL Image (作为条件输入)
        img_np = condition_img.squeeze(0).clamp(-1, 1)
        img_np = ((img_np + 1.0) * 127.5).clamp(0, 255)
        img_np = img_np.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        condition_pil = PIL.Image.fromarray(img_np)

        generator = torch.Generator(device=self.device).manual_seed(seed)

        # 根据是否使用 ControlNet 选择推理路径
        if hasattr(self.pipe, "controlnet") and self.pipe.controlnet is not None:
            result = self.pipe(
                prompt="",  # 空提示词（无条件增强）
                negative_prompt="blur, noise, artifact, distortion, low quality",
                image=condition_pil,  # 作为 ControlNet 条件输入
                control_image=condition_pil,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                controlnet_conditioning_scale=strength,
                generator=generator,
                output_type="pil",
            ).images[0]
        else:
            # img2img 模式
            result = self.pipe(
                prompt="",
                negative_prompt="blur, noise, artifact, distortion, low quality",
                image=condition_pil,
                strength=strength,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
                output_type="pil",
            ).images[0]

        # PIL -> Tensor
        result_np = np.array(result).astype(np.float32)
        result_tensor = (
            torch.from_numpy(result_np)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device)
        )
        result_tensor = result_tensor / 127.5 - 1.0

        return result_tensor


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def download_weights(weights_dir: str = "weights/") -> Dict[str, str]:
    """
    下载所有预训练权重（Stage 1 + Stage 2）。

    Args:
        weights_dir: 权重存储根目录

    Returns:
        Dict: 下载后的文件路径映射
    """
    os.makedirs(weights_dir, exist_ok=True)

    downloaded = {}
    repo_id = DIFFBIR_REPO

    # 尝试从 HuggingFace Hub 下载
    all_files = {**STAGE1_FILES, **STAGE2_FILES}

    for hf_filename, local_subpath in all_files.items():
        local_path = os.path.join(weights_dir, local_subpath)
        if os.path.exists(local_path):
            logger.info(f"Already exists: {local_path}")
            downloaded[hf_filename] = local_path
            continue

        try:
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            result = hf_hub_download(
                repo_id=repo_id,
                filename=hf_filename,
                local_dir=weights_dir,
                local_dir_use_symlinks=False,
            )
            downloaded[hf_filename] = result
            logger.info(f"Downloaded: {hf_filename} -> {result}")
        except Exception as e:
            logger.error(f"Failed to download {hf_filename}: {e}")

    return downloaded


def build_enhancer(
    config: dict,
    device: str = "cuda",
) -> DiffusionEnhancer:
    """
    根据配置构建扩散增强模型。

    Args:
        config: 模型配置字典（来自 config.yaml）
        device: 推理设备

    Returns:
        DiffusionEnhancer: 可调用的扩散增强器
    """
    model_cfg = config.get("model", {}).get("diffbir", {})
    stage2_cfg = model_cfg.get("stage2", {})

    enhancer = DiffusionEnhancer(
        sd_model_id=stage2_cfg.get(
            "sd_version", "stabilityai/stable-diffusion-2-1-base"
        ),
        controlnet_path=stage2_cfg.get("controlnet_path", None),
        device=device,
        torch_dtype=torch.float16 if config.get("model", {}).get("precision") == "fp16" else torch.float32,
    )

    return enhancer

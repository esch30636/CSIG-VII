# Channel02 — Real-ESRGAN + GFPGAN 图像增强管线

基于 GAN 的图像增强：Real-ESRGAN 做超分辨率，GFPGAN 做人脸修复，适合人像和通用图像增强。

## 环境

```bash
conda env create -f env.yml   # 环境名: channel02
conda activate channel02
```

核心依赖：PyTorch (CUDA 12.1)、realesrgan、gfpgan、basicsr、facexlib

## 运行

```bash
# 基础运行
python run.py

# 灵活运行（支持 CLI 参数）
python runner.py --input <path> --output <path> --outscale 4
```

## 下载预训练模型

首次使用前必须下载模型权重：

```bash
bash scripts/download_models.sh
```

下载的模型：
- `RealESRGAN_x4plus.pth` (~65MB) — 超分辨率模型
- `GFPGANv1.4.pth` (~335MB) — 人脸修复模型

## 源码结构

```
src/
├── models/
│   ├── super_resolution.py    # Real-ESRGAN 封装（支持 tile 推理）
│   └── face_restoration.py    # GFPGAN 封装（支持背景超分）
├── pipeline/
│   └── enhancement.py         # 主增强管线：超分 → 人脸修复 → 输出
└── utils/
    ├── image.py               # 图像加载/保存/tensor 转换
    └── metrics.py             # PSNR、SSIM、LPIPS 评估指标
```

## 处理流程

1. `run.py` 加载 `config/default.yaml`
2. 创建 `EnhancementPipeline` 实例
3. 对每张输入图像依次执行：
   - **Stage 1** — Real-ESRGAN 超分辨率（默认 4x）
   - **Stage 2** — GFPGAN 人脸修复（检测到人脸时生效）
4. 保存增强后的图像到 `output_dir`

## 配置 (`config/default.yaml`)

```yaml
input_dir: "./test_images"
output_dir: "./output_dir"
model:
  super_resolution:
    model_path: "./model_dir/RealESRGAN_x4plus.pth"
    outscale: 4          # 输出放大倍数
    tile: 0              # tile 大小（0=不使用 tile）
    tile_pad: 10         # tile 填充像素
  face_restoration:
    model_path: "./model_dir/GFPGANv1.4.pth"
    upscale: 4           # 放大倍数
    bg_upsampler: "realesrgan"  # 背景超分器
device: "cuda"
batch_size: 1
seed: 42
```

## 脚本

- `scripts/download_models.sh` — 下载预训练模型权重
- `scripts/run_batch.sh` — 批量处理多张图像

## 注意事项

- 必须先运行 `download_models.sh` 下载模型到 `model_dir/`
- `tile` 参数控制大图像的分块推理：显存不足时设置 `tile: 192` 或 `tile: 256`
- GFPGAN 仅在检测到人脸时生效，非人脸图像只走 Real-ESRGAN 超分
- `runner.py` 提供 CLI 接口，适合调试和单次运行

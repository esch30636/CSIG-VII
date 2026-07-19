# Channel01 — DiffBIR 图像增强管线

基于 DiffBIR 架构的图像增强：先用 SwinIR 做图像修复，再用 Stable Diffusion img2img 做引导精修。

## 环境

```bash
conda env create -f env.yml   # 环境名: channel01
conda activate channel01
```

核心依赖：PyTorch (CUDA 12.1)、diffusers、transformers、accelerate、basicsr、lpips

## 运行

```bash
python run.py
```

输入/输出目录和模型参数在 `config/default.yaml` 中配置。

## 源码结构

```
src/
├── models/
│   ├── restoration.py    # SwinIR 修复模型封装（基于 BasicSR）
│   └── diffusion.py      # Stable Diffusion 2.1 img2img 封装
├── pipeline/
│   └── enhancement.py    # 主增强管线：restoration → diffusion → 输出
└── utils/
    ├── image.py          # 图像加载/保存/tensor 转换
    └── metrics.py        # PSNR、SSIM、LPIPS 评估指标
```

## 处理流程

1. `run.py` 加载 `config/default.yaml`
2. 创建 `EnhancementPipeline` 实例
3. 对每张输入图像依次执行：
   - **Stage 1** — SwinIR 修复（去噪/超分）
   - **Stage 2** — SD img2img 精修（基于文本引导的扩散生成）
4. 保存增强后的图像到 `output_dir`

## 配置 (`config/default.yaml`)

```yaml
input_dir: "./test_images"
output_dir: "./output_dir"
model:
  restoration:
    model_path: "./model_dir/restoration.pth"  # SwinIR 权重
    upscale: 1                                  # 放大倍数
  diffusion:
    model_id: "stabilityai/stable-diffusion-2-1-base"  # HF 模型 ID
    guidance_scale: 7.5                         # CFG 引导强度
    num_inference_steps: 50                     # 扩散步数
    strength: 0.5                               # img2img 噪声强度
device: "cuda"
batch_size: 1
seed: 42
```

## 注意事项

- Stable Diffusion 模型首次运行会从 Hugging Face 自动下载（~5GB）
- `model_dir/restoration.pth` 需要手动准备
- `strength` 控制扩散加噪程度：值越大改动越大，值越小越接近原图
- `guidance_scale` 控制文本引导强度：值越大越贴合引导，值越小越自由

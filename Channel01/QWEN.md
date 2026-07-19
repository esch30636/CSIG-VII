# Channel01 — DiffBIR v2.1 图像增强（赛道一：质量优先）

基于官方 DiffBIR v2.1 的图像增强管线，以 subprocess 方式封装调用。采用两阶段架构：SwinIR 去退化 + IRControlNet + SD 2.1-zsnr 引导精修。

## 状态

✅ 完成。100 张测试图像已全部处理，输出在 `output_dir/`。最优超参：cfg_scale=3.0, steps=50, SSIM=0.575, LPIPS=0.664。

## 环境

```bash
conda env create -f env_diffbir.yml   # 环境名: diffbir
conda activate diffbir
```

核心依赖：PyTorch 2.2.2+cu118，依赖 `third_party/DiffBIR/requirements.txt`

## 运行

```bash
python run.py --input_dir data/test --output_dir output_dir --cfg_scale 3.0 --steps 50
```

## 架构（两阶段）

1. **Stage 1 — SwinIR 去退化：** Swin Transformer 模型去除模糊/噪声，产出干净的中间图像
2. **Stage 2 — IRControlNet + SD 2.1-zsnr：** 中间图像作为条件，潜空间扩散模型精修细节和纹理

## 4K 图像处理（四级 Tiled Inference）

为在 8GB 显存内处理 4K 图像，采用四级分块推理：
- SwinIR：256×256 tiles
- VAE：256×256 tiles
- UNet：512×512 latent tiles
- 峰值显存优化至 ~4.4GB（原始 >5.5GB 会 OOM）

## 源码结构

```
Channel01/
├── run.py                    # 主入口：subprocess 调用 DiffBIR inference.py，PNG→JPG 后处理
├── evaluate.py               # 评估指标（PSNR, SSIM, LPIPS）
├── env_diffbir.yml           # Conda 环境定义
├── config/
│   └── config.yaml           # DiffBIR 推理参数
├── third_party/
│   └── DiffBIR/              # 官方 DiffBIR 仓库 clone（不在版本控制中）
├── data/
│   ├── test/                 # 100 张 4K 测试图像
│   └── eval/                 # 5 对评估图像
├── output_dir/               # 100 张处理完成的输出图像
├── scripts/
│   ├── download_weights_mirror.py  # HF 镜像下载权重（hf-mirror.com）
│   ├── run_headless.sh             # 关闭显示管理器释放显存后运行推理
│   └── auto_tune_fast.sh           # 超参自动搜索脚本
└── src/                      # ⚠️ 已废弃 [DEPRECATED]
                              # 早期 diffusers 方案残留，仅保留参考
                              # diffusers 无法加载 DiffBIR 原生 LDM 格式权重
```

## 配置 (`config/config.yaml`)

```yaml
cfg_scale: 3.0          # CFG 引导强度（最优值）
steps: 50               # 扩散采样步数
cldm_tile_size: 512     # 显存不足时降至 384 或 256
precision: bf16         # bfloat16 精度
```

## 预训练权重（共 ~6.7GB）

| 文件 | 大小 | 说明 |
|------|------|------|
| `realesrgan_s4_swinir_100k.pth` | 86MB | SwinIR 去退化模型 |
| `sd2.1-base-zsnr-laionaes5.ckpt` | 5.16GB | SD 2.1 零信噪比扩散模型 |
| `DiffBIR_v2.1.pt` | 1.45GB | DiffBIR v2.1 ControlNet |

使用 `scripts/download_weights_mirror.py` 通过 HF 镜像下载。

## ⚠️ 重要注意事项

- `third_party/DiffBIR/` 是 git clone 且不在版本控制中。重新 clone 会丢失 `diffbir/inference/loop.py` 中的 VRAM 优化补丁（bf16 CPU→GPU 加载策略）
- `src/` 目录下的代码已全部废弃，是早期尝试用 diffusers 库加载的残留方案
- `env.yml`（diffusers 版本）不是当前使用的环境，应使用 `env_diffbir.yml`
- 直连 HuggingFace 被封锁，权重必须通过 `hf-mirror.com` 预下载

# CSIG-VII

多通道图像增强管线项目，包含两个独立的处理通道（Channel01 和 Channel02），分别采用不同的技术路线实现图像超分辨率与修复。

## 项目结构

```
CSIG-VII/
├── Channel01/    # DiffBIR 方案：SwinIR 修复 + Stable Diffusion img2img 精修
└── Channel02/    # GAN 方案：Real-ESRGAN 超分 + GFPGAN 人脸修复
```

## 环境配置

两个通道使用独立的 conda 环境（均为 Python 3.10 + CUDA 12.1）：

```bash
# Channel01
conda env create -f Channel01/env.yml   # 环境名: channel01
conda activate channel01

# Channel02
conda env create -f Channel02/env.yml   # 环境名: channel02
conda activate channel02
```

## 运行方式

```bash
# Channel01
cd Channel01 && python run.py

# Channel02
cd Channel02 && python run.py
```

两个通道默认从 `./test_images` 读取输入，输出到 `./output_dir`。

## 两个通道的区别

| | Channel01 | Channel02 |
|---|---|---|
| **技术路线** | 扩散模型（DiffBIR） | GAN（Real-ESRGAN + GFPGAN） |
| **修复模型** | SwinIR (BasicSR) | Real-ESRGAN |
| **精修模型** | Stable Diffusion 2.1 img2img | GFPGAN（人脸专用） |
| **优势** | 通用性强，高质量精修 | 速度快，人脸效果好 |
| **模型体积** | 大（SD 2.1 ~5GB） | 小（~65MB + ~335MB） |

## 共同模式

- 配置格式：YAML，位于 `config/default.yaml`
- 源码结构：`src/models/`、`src/pipeline/`、`src/utils/`
- 评估指标：PSNR、SSIM、LPIPS
- 默认参数：`device: "cuda"`、`batch_size: 1`、`seed: 42`

## 注意事项

- 两个通道的模型和配置不可混用
- Channel01 的 Stable Diffusion 模型首次运行会自动从 Hugging Face 下载
- Channel02 需要先运行 `scripts/download_models.sh` 下载预训练权重
- 输入目录 `test_images/` 需要用户自行准备
- 根目录的 `REAMDE.md` 有拼写错误（应为 `README.md`）

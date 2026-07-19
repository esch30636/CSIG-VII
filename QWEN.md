# CSIG-VII

CSIG-6 图像增强竞赛项目，包含两个赛道（Channel01 和 Channel02），目标是对低质量 4K 图像进行增强处理，提交 100 张测试图像（case1.jpg ~ case100.jpg）的增强结果。

## 项目结构

```
CSIG-VII/
├── Channel01/    # 赛道一：质量优先，使用 DiffBIR v2.1（多模型管线）
└── Channel02/    # 赛道二：效率优先，自定义轻量扩散 UNet（~15M 参数）
```

## 两个赛道的区别

| | Channel01（赛道一） | Channel02（赛道二） |
|---|---|---|
| **目标** | 质量优先，计算成本次要 | 质量与速度平衡 |
| **技术** | 官方 DiffBIR v2.1（第三方库） | 自研轻量 UNet（从头构建） |
| **架构** | SwinIR + SD 2.1 + IRControlNet（多模型） | 单个 LightweightUNet（像素空间扩散） |
| **参数量** | 数十亿（SwinIR + SD UNet + ControlNet） | ~1500 万 |
| **扩散类型** | 潜空间扩散（VAE 压缩） | 像素空间扩散（无 VAE） |
| **推理步数** | 50 步（Spaced DDPM） | 4 步（DDIM） |
| **精度** | bfloat16 | fp32（质量）/ fp16（速度评测） |
| **文本条件** | OpenCLIP + CFG（w=3.0） | 无（纯视觉模型） |
| **状态** | ✅ 完成（100 张输出已生成） | ❌ 未完成（需训练数据 + 训练） |

## 环境配置

两个通道使用独立的 conda 环境：

```bash
# Channel01（环境名: diffbir）
conda env create -f Channel01/env_diffbir.yml
conda activate diffbir

# Channel02（环境名: csig6_efficient_diffusion）
conda env create -f Channel02/env.yml
conda activate csig6_efficient_diffusion
```

## 运行方式

```bash
# Channel01
cd Channel01
python run.py --input_dir data/test --output_dir output_dir --cfg_scale 3.0 --steps 50

# Channel02
cd Channel02
python run.py --checkpoint weights/best_model.pth --input_dir "2/赛题二/测试集" --output_dir output_dir
# 或竞赛评测模式
python runner.py --model_dir model_dir --benchmark
```

## 共同约定

- **语言：** 代码注释中英双语（中文为主）
- **图像 I/O：** OpenCV（`cv2`），BGR→RGB 转换
- **配置：** YAML + CLI 参数覆盖
- **输出命名：** `caseN.jpg` 格式
- **分辨率：** 输入输出分辨率必须一致
- **Git 排除：** 模型权重、数据目录、第三方代码、输出产物均在 `.gitignore`

## 注意事项

- 两个通道的模型和配置不可混用
- HuggingFace 直连被封锁，需使用 `hf-mirror.com` 代理下载权重
- Channel01 的 `third_party/DiffBIR/` 是 git clone，不在版本控制中；重新 clone 会覆盖 VRAM 优化补丁
- Channel02 的 `weights/` 目录为空，需要先准备训练数据并完成训练
- 根目录的 `REAMDE.md` 有拼写错误（应为 `README.md`）

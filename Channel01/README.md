# CSIG-6 赛道一：基于AIGC的可控图像增强

## 赛题背景

当前基于AIGC的图像增强方法在复杂场景下常面临可控性不足的问题，易导致细节失真或过度处理，难以在提升画质的同时保持内容真实自然。本赛题聚焦于提升生成式模型在挑战性场景下的可控增强能力，旨在实现既"清晰"又"真实"的图像质量提升。

### 挑战性场景
- 小人脸（Small Faces）
- 文字（Text）
- 密集绿植（Dense Vegetation）
- 钟表（Clocks）
- 鸟类（Birds）

## 整体目标

使用AIGC模型对输入图像中具有挑战性的场景元素进行高质量、可控的图像增强。要求在显著提升图像清晰度的同时，保持增强结果的真实性与自然感，避免引入伪影或失真。处理前后需确保：

- 图像内容一致
- 分辨率不变（4K）
- 色彩与结构自然协调

最终结果将依据其与理想高质量参考图像（Ground Truth）的接近程度进行评分。

## 数据集

### 验证集（evaluation）
- 共5组数据对，每组包含输入图像及对应的参考图（Ground Truth）
- 供参赛者验证算法效果，此部分结果无需提交

### 测试集（test）
- 共100组低质量图像（Ground Truth不公开）
- 涵盖五类挑战场景
- 分辨率均为4K

## 考核指标

- **模型架构要求**：需采用 Diffusion 架构
- **评价方式**：多项有参考和无参考指标的综合加权得分
- **排名依据**：综合得分排序
- **提交频率**：每周一次上传机会

## 提交要求

1. 处理结果严格与对应测试图名称匹配，不包含中文符号
   - 例如：测试组为 `case1`，则提交的处理结果命名为 `case1.jpg`
2. 所有材料存储到 `output_dir` 文件夹内
3. 打包为 `.zip` 压缩文件，目录格式如下：

```
my_work.zip
└── output_dir
    ├── case1.jpg
    ├── case2.jpg
    ├── case3.jpg
    ├── case4.jpg
    └── .....
```

## 环境要求

- Ubuntu 24.04
- Anaconda / Miniconda
- Python 3.10+
- CUDA 12.1+

## 快速开始

### 1. 创建虚拟环境

```bash
conda env create -f env.yml
conda activate csig6_img_enhance
```

### 2. 下载预训练权重

首次运行时会自动下载 DiffBIR 预训练权重，或手动下载：

```bash
# 创建权重目录
mkdir -p weights

# 下载 DiffBIR v2 权重（需联网）
python -c "from src.model_loader import download_weights; download_weights('weights/')"
```

### 3. 准备数据

将测试集图像放入 `data/test/` 目录：

```
data/
└── test/
    ├── case1.png (或其他格式)
    ├── case2.png
    ├── ...
    └── case100.png
```

### 4. 运行增强

```bash
# 处理所有测试图像
python run.py --input_dir data/test --output_dir output_dir

# 处理单张图像
python run.py --input data/test/case1.png --output output_dir/case1.jpg

# 使用自定义 tile 大小（显存不足时减小此值）
python run.py --input_dir data/test --output_dir output_dir --tile_size 384 --tile_overlap 48

# 指定GPU
python run.py --input_dir data/test --output_dir output_dir --device cuda:0
```

### 5. 打包提交

```bash
zip -r my_work.zip output_dir/
```

## 项目结构

```
Channel01/
├── README.md                 # 本文件
├── env.yml                   # Conda 环境配置
├── run.py                    # 主入口脚本
├── config/
│   └── config.yaml           # 模型与推理配置
├── src/
│   ├── __init__.py
│   ├── pipeline.py           # 扩散模型增强流水线
│   ├── model_loader.py       # 模型加载与下载
│   ├── tile_processor.py     # 4K图像分块处理
│   └── utils.py              # 工具函数
├── data/
│   └── test/                 # 测试图像（用户自行放置）
├── output_dir/               # 输出结果
└── weights/                  # 预训练权重
```

## 技术路线

本方案基于 **DiffBIR**（Diffusion-based Blind Image Restoration）架构：

1. **第一阶段（退化去除）**：使用 SwinIR 网络进行初步去噪和退化修复
2. **第二阶段（细节生成）**：基于 Stable Diffusion 的扩散模型进行纹理和细节增强
   - 利用预训练 VAE 进行潜空间编解码
   - 通过 ControlNet 类条件注入机制，以低质量图像为指导
3. **分块策略**：针对4K分辨率图像，采用重叠分块处理策略
   - 默认 tile size: 512×512
   - 默认 overlap: 64px
   - 分块推理后无缝拼接

## 参考

- DiffBIR: [https://github.com/XPixelGroup/DiffBIR](https://github.com/XPixelGroup/DiffBIR)
- Stable Diffusion: [https://github.com/Stability-AI/stablediffusion](https://github.com/Stability-AI/stablediffusion)

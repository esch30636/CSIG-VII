# CSIG-6 赛道二：基于高效Diffusion架构的图像增强

## 赛题背景

基于Diffusion的模型往往计算成本高，难以在资源受限环境中部署。本赛题聚焦于设计高效的Diffusion架构，在控制计算时延的前提下实现高质量图像增强。

## 目标

设计并实现轻量化的Diffusion模型，对输入的低质量图像进行清晰度增强。要求在显著提升图像视觉质量的同时，严格控制推理时延。最终结果将依据增强质量与模型轻量化程度的综合表现进行评分。

## 数据集

### 验证集（evaluation）
- 共3组数据对，每组包含输入图像及对应的参考图（Ground Truth）
- 供参赛者验证算法效果，此部分结果无需提交

### 测试集（test）
- 共100组低质量图像（Ground Truth不公开）
- 覆盖建筑、绿植、夜景等多种真实场景
- 分辨率均为4K

## 考核指标

模型需采用 **Diffusion 架构**。综合得分由以下两部分加权计算（具体公式在决赛入围名单时公布）：

### 感知指标
- 使用有参考和无参考感知指标进行加权计算
- 有参考指标通过增强后图像和 Ground Truth 的比较计算得到

### 推理时延加速比
- Diffusion 的输入和输出分辨率均为 **512×512**
- 在单块显卡上评测时延
- 以 **OSEDIFF** 时延作为基准计算加速比

### 排名依据
- 综合得分排序
- 每个参赛队伍每周有一次上传结果的机会

## 提交要求

需提交以下三项材料，上传网站进行判分计算与排序。**初赛截止时排名前10的队伍进入决赛**。

### 提交材料
1. **100组测试图像的处理结果**（jpg格式）
2. **用于测速可执行的文件** — 通过 `torch.jit` 导出可跨平台执行的模型
3. **能够运行可执行模型的推理代码** — 用于推理时延测速（参考官方提供的样例代码）

### 提交规范
- 处理结果严格与对应测试图名称匹配，不包含中文符号
  - 例如：测试组为 `case1`，则提交的处理结果命名为 `case1.jpg`
- 所有材料存储到对应文件夹内，打包为 `.zip` 压缩文件
- 目录格式如下：

```
my_work.zip
├── output_dir
│   ├── case1.jpg
│   ├── case2.jpg
│   ├── case3.jpg
│   ├── case4.jpg
│   └── .....
└── model_dir
    ├── your_model.pt          # torch.jit 导出的可执行模型文件
    └── runner.py              # 推理代码（参考提交样例实现）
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
conda activate csig6_efficient_diffusion
```

### 2. 准备数据

将测试集图像放入 `data/test/` 目录：

```
data/
└── test/
    ├── case1.png
    ├── case2.png
    ├── ...
    └── case100.png
```

### 3. 运行增强

```bash
# 处理所有测试图像（4K tiling 模式）
python run.py --input_dir data/test --output_dir output_dir

# 处理单张图像
python run.py --input data/test/case1.png --output output_dir/case1.jpg

# 指定推理步数和 tile 大小
python run.py --input_dir data/test --output_dir output_dir --num_steps 4 --tile_size 512 --tile_overlap 64

# 指定 GPU
python run.py --input_dir data/test --output_dir output_dir --device cuda:0
```

### 4. 导出模型（用于提交）

```bash
python -m src.export --config config/config.yaml --checkpoint weights/best_model.pth --output model_dir/your_model.pt
```

### 5. 测速验证

```bash
python model_dir/runner.py --model model_dir/your_model.pt --input data/test/case1.png
```

### 6. 打包提交

```bash
zip -r my_work.zip output_dir/ model_dir/
```

## 项目结构

```
Channel02/
├── README.md                     # 本文件
├── env.yml                       # Conda 环境配置
├── run.py                        # 主入口脚本（批量推理）
├── runner.py                     # 推理测速脚本（提交用）
├── config/
│   └── config.yaml               # 模型与推理配置
├── src/
│   ├── __init__.py
│   ├── model.py                  # 轻量化 Diffusion UNet
│   ├── pipeline.py               # 扩散模型推理流水线
│   ├── tile_processor.py         # 4K 图像分块处理
│   ├── model_loader.py           # 模型加载
│   ├── export.py                 # TorchScript 导出
│   └── utils.py                  # 工具函数
├── scripts/
│   └── train.py                  # 训练脚本
├── data/
│   └── test/                     # 测试图像（用户自行放置）
├── output_dir/                   # 输出结果
├── model_dir/                    # 提交模型目录
└── weights/                      # 训练权重
```

## 技术路线

本方案设计了一种**高效的像素空间条件扩散模型**用于图像增强：

### 模型架构
1. **轻量化 UNet**：基于紧凑的残差块和注意力机制，参数量约 15M
   - 基础通道数：64（相比标准 UNet 的 320 大幅减少）
   - 四级编码器-解码器结构，仅在瓶颈层使用自注意力
   - 通过拼接方式将低质量图像作为条件注入（6 通道输入）
2. **条件扩散机制**：低质量图像与当前噪声图像拼接作为模型输入，引导去噪方向
3. **DDIM 采样**：支持 2-8 步推理，默认 4 步，在速度和质量间取得平衡

### 推理优化
- **4K 分块策略**：针对 4K 分辨率，采用重叠分块处理
  - 默认 tile size: 512×512
  - 默认 overlap: 64px
  - 重叠区域使用线性混合（feathering）消除拼接痕迹
- **TorchScript 导出**：通过 `torch.jit.trace` 导出优化后的模型，支持跨平台部署
- **速度目标**：512×512 推理延迟优于 OSEDIFF 基准

### 后续优化方向
- 渐进式蒸馏（Progressive Distillation）减少推理步数至 1-2 步
- 潜空间扩散（Latent Diffusion）进一步降低计算量
- 结构重参数化（Structural Re-parameterization）优化推理图

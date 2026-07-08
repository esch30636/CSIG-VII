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
- CUDA 12.1+（DiffBIR 默认 cu118 wheel，通常兼容）
- 网络：HuggingFace 直连被墙时用镜像 `hf-mirror.com`（已内置）

## 快速开始

> 本方案以**官方 DiffBIR v2.1** 为推理内核（Diffusion 架构），`run.py` 是其编排器。

### 1. 克隆官方 DiffBIR

```bash
cd Channel01
git clone https://github.com/XPixelGroup/DiffBIR third_party/DiffBIR
```

### 2. 创建环境

```bash
conda env create -f env_diffbir.yml
conda activate diffbir
```

### 3. 镜像下载预训练权重

HF 直连被墙，DiffBIR 自带的下载会失败，故用镜像预取到 `third_party/DiffBIR/weights/`：

```bash
python scripts/download_weights_mirror.py
```

下载 3 份 v2.1 权重（约 6.7GB）：`realesrgan_s4_swinir_100k.pth`、
`sd2.1-base-zsnr-laionaes5.ckpt`、`DiffBIR_v2.1.pt`。

### 4. 准备数据

```
data/
├── test/            # 测试集 100 张 caseN.jpg（提交对象）
└── eval/
    ├── lq/          # 验证集低质输入 case1~5.jpg
    └── gt/          # 验证集参考图 case1~5.jpg（本地评分）
```

### 5. 验证集调参（可选但推荐）

```bash
# 增强验证集
python run.py --input_dir data/eval/lq --output_dir output_eval --steps 50 --cfg_scale 4

# 计算 PSNR / SSIM / LPIPS
python evaluate.py --pred_dir output_eval --gt_dir data/eval/gt --csv eval.csv
```

改 `--steps` / `--cfg_scale` / `--cldm_tile_size` 重复对比。

### 6. 处理测试集

```bash
# 先单图冒烟测试
python run.py --input data/eval/lq/case1.jpg --output output_smoke/case1.jpg --steps 20

# 全量（100 张 4K，耗时较长）
python run.py --input_dir data/test --output_dir output_dir
```

输出 `output_dir/caseN.jpg`，分辨率与输入一致（4K）。

### 7. 打包提交

```bash
zip -r my_work.zip output_dir/
```

## 项目结构

```
Channel01/
├── README.md
├── env_diffbir.yml           # DiffBIR 环境（当前使用）
├── env.yml                   # [废弃] 旧 diffusers 骨架环境
├── run.py                    # 主编排器：subprocess 调用 DiffBIR + 后处理
├── evaluate.py               # 验证集评估（PSNR/SSIM/LPIPS）
├── config/
│   └── config.yaml           # DiffBIR 推理参数
├── scripts/
│   └── download_weights_mirror.py  # 镜像下载权重
├── src/                      # [废弃] 早期 diffusers 骨架，保留仅作记录
├── third_party/
│   └── DiffBIR/              # 官方仓库（git clone，不入库）
│       └── weights/          # 预训练权重（镜像下载，不入库）
├── data/                     # 数据（不入库）
└── output_dir/               # 输出结果
```

## 技术路线

本方案直接集成 **官方 DiffBIR v2.1**（Diffusion-based Blind Image Restoration）：

1. **第一阶段（退化去除）**：SwinIR（`realesrgan_s4_swinir_100k.pth`）初步去噪/去退化
2. **第二阶段（细节生成）**：IRControlNet + Stable Diffusion 2.1-zsnr（`DiffBIR_v2.1.pt`）扩散增强
3. **分辨率不变**：`--upscale 1`，4K 进 = 4K 出（赛题要求）
4. **4K 分块**：DiffBIR 原生分块（cleaner / VAE encoder / VAE decoder / cldm 四级），8GB 显存可跑
5. **编排层**：`run.py` 用 subprocess 调用 DiffBIR，并将输出 `{stem}.png` 后处理为 `caseN.jpg`

> 关键控制参数：`--steps`（步数）、`--cfg_scale`（引导强度，过大伤保真度）、`--cldm_tile_size`（显存）。

## 参考

- DiffBIR: [https://github.com/XPixelGroup/DiffBIR](https://github.com/XPixelGroup/DiffBIR)
- Stable Diffusion: [https://github.com/Stability-AI/stablediffusion](https://github.com/Stability-AI/stablediffusion)

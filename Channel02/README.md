# CSIG-6 赛道二：基于高效 Diffusion 架构的图像增强

## 赛题背景

基于 Diffusion 的模型往往计算成本高，难以在资源受限环境中部署。本赛题聚焦于设计高效的 Diffusion 架构，在控制计算时延的前提下实现高质量图像增强。

## 目标

设计并实现轻量化的 Diffusion 模型，对输入的低质量图像进行清晰度增强。要求在显著提升图像视觉质量的同时，严格控制推理时延。最终结果将依据增强质量与模型轻量化程度的综合表现进行评分。

---

## 数据集

### 组委会官方文件（`2/` 目录）

| 路径 | 内容 | 说明 |
|------|------|------|
| `2/赛题二/测试集/` | `case1.jpg` ~ `case100.jpg`（100 张） | 4K 低质量图像，GT 不公开 |
| `2/赛题二/验证集/` | `case1~3` 各有 `_lq.jpg` + `_gt.png/.jpg` | 共 3 组配对数据，供本地验证 |
| `2/runner.py/runner.py` | 组委会参考 runner | **接口契约**——提交的 runner 必须与此签名兼容 |

### 验证集详情

```
2/赛题二/验证集/
├── case1_lq.jpg  (1.6 MB)    case1_gt.png  (3.5 MB)
├── case2_lq.jpg  (1.5 MB)    case2_gt.png  (9.2 MB)
└── case3_lq.jpg  (1.5 MB)    case3_gt.jpg  (14.2 MB)
```

---

## 考核指标

模型需采用 **Diffusion 架构**。综合得分由以下两部分加权计算：

### 感知指标
- 使用有参考和无参考感知指标进行加权计算
- 有参考指标通过增强后图像和 Ground Truth 的比较计算得到

### 推理时延加速比
- Diffusion 的输入和输出分辨率均为 **512×512**
- 在单块显卡上评测时延
- 以 **OSEDIFF** 时延作为基准计算加速比
- **所有模型必须使用 fp16 精度**以公平比较

### 排名依据
- 综合得分排序
- 每个参赛队伍每周有一次上传结果的机会

---

## 提交要求

需提交以下三项材料，上传网站进行判分计算与排序。**初赛截止时排名前 10 的队伍进入决赛**。

### 提交材料
1. **100 组测试图像的处理结果**（jpg 格式）
2. **用于测速可执行的文件** — 通过 `torch.jit` 导出可跨平台执行的模型
3. **能够运行可执行模型的推理代码** — `runner.py`，与组委会接口兼容

### 目录格式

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
    ├── config.yaml            # 模型与推理配置（runner.py 读取）
    └── runner.py              # 推理代码（与组委会 Runner 接口兼容）
```

---

## 项目结构

```
Channel02/
├── README.md                     # 本文件
├── env.yml                       # Conda 环境配置
├── run.py                        # 主入口脚本（批量推理，质量评测用）
├── runner.py                     # 推理测速脚本（提交用，自包含零依赖）
├── config/
│   └── config.yaml               # 模型架构与推理配置
├── src/
│   ├── __init__.py
│   ├── model.py                  # 轻量化 Diffusion UNet（~15M 参数）
│   ├── pipeline.py               # 扩散模型 DDIM 推理流水线
│   ├── tile_processor.py         # 4K 图像分块处理（重叠羽化混合）
│   ├── model_loader.py           # 模型创建 / checkpoint 加载
│   ├── export.py                 # TorchScript 导出（支持 fp16）
│   └── utils.py                  # 图像 I/O、日志工具
├── scripts/
│   └── train.py                  # 训练脚本（DDPM + AMP）
├── model_dir/
│   ├── config.yaml               # 提交用模型目录配置
│   ├── your_model.pt             # 导出后的 JIT 模型（需运行 export）
│   └── runner.py                 # → 提交时从项目根复制过来
├── weights/                      # 训练权重（.pth checkpoint）
├── output_dir/                   # 批量推理输出
├── data/                         # 用户自行放置测试图像
│   └── test/
└── 2/                            # 组委会官方下发文件
    └── 赛题二/
        ├── 测试集/   (100 张 4K 低质量图)
        ├── 验证集/   (3 组配对数据)
        └── runner.py/runner.py   (官方参考 runner)
```

---

## 技术架构

### 模型：LightweightUNet（像素空间条件扩散）

| 属性 | 值 |
|------|-----|
| 参数量 | ~15M |
| 输入 | `(B, 6, H, W)` — 3ch 退化图 + 3ch 噪声图拼接 |
| 输出 | `(B, 3, H, W)` — 噪声预测 ε_θ |
| 基础通道 | 64（标准 UNet 为 320） |
| 编码器 | 4 级，通道倍数 `[1, 2, 4, 4]` |
| 注意力 | 仅在瓶颈层使用多头自注意力 |
| 时间嵌入 | 正弦位置编码 + MLP |
| 条件方式 | 退化图与噪声图通道拼接（6ch → 3ch） |
| 预测目标 | ε-prediction（预测噪声，非 x₀） |

### 推理：DDIM 采样

```
输入: 退化图 (degraded)  [0,1] 范围
  ↓
1. noisy = N(0, I)
2. for t in [T-1, ..., 0]:          # 默认 4 步
     model_input = concat(degraded, noisy)   # (1, 6, H, W)
     ε_θ = UNet(model_input, t)             # 噪声预测
     noisy = DDIM_step(noisy, ε_θ, t, t_prev)  # Song 2021 公式
3. output = clamp(noisy, 0, 1)
```

DDIM 公式（Song et al. 2021）：

```
x̂₀   = (x_t − √(1−α_t) · ε_θ) / √α_t
σ_t   = η · √((1−α_{t-1})/(1−α_t)) · √(1 − α_t/α_{t-1})
x_{t-1} = √α_{t-1} · x̂₀ + √(1−α_{t-1}−σ_t²) · ε_θ + σ_t · z
```

- `η = 0` → 确定性 DDIM（默认，可复现结果）
- `η > 0` → 随机 DDIM（增加多样性）

### 4K 分块策略（TileProcessor）

针对 4K 分辨率测试图像：

```
┌─────────────────────────┐
│  tile 0  │  tile 1  │  │     tile_size = 512
│          │← overlap →│  │     overlap  = 64
├──────────┼──────────┤  │     stride   = 512 - 64 = 448
│  tile 2  │  tile 3  │  │
│          │          │  │     重叠区域使用线性羽化（feathering）
└─────────────────────────┘     消除拼接痕迹
```

### 两套推理代码的分工

| | `run.py` (质量评测) | `runner.py` (速度评测) |
|---|---|---|
| **用途** | 批量处理 100 张 4K 测试图 | 单张 512×512 推理测速 |
| **模型加载** | checkpoint `.pth` → eager mode | JIT `.pt` → `torch.jit.load` |
| **精度** | fp32（追求质量） | fp16 / fp32 自适应 |
| **分块** | TileProcessor（512 tile + overlap） | 不需要（输入固定 512×512） |
| **依赖** | `src/` 模块 | **零依赖，完全自包含** |
| **入口** | CLI: `python run.py --input_dir ...` | `from runner import Runner` |
| **输出** | `output_dir/case*.jpg` | `(1,3,512,512)` tensor in [-1,1] |

### Runner 接口对齐

提交的 `runner.py` 与组委会 `2/runner.py/runner.py` 接口完全兼容：

```python
from runner import Runner

runner = Runner("model_dir")                        # 组委会：传目录路径
output = runner.infer(input_tensor, prompt="")      # 组委会：调用 infer()
# input_tensor:  (1, 3, 512, 512) in [-1, 1]
# output:        (1, 3, 512, 512) in [-1, 1]
```

与组委会 OSEDiff 参考实现的差异（有意为之）：

| 维度 | 组委会 OSEDiff 参考 | 本项目 LightDiffEnhance |
|------|---------------------|------------------------|
| 文本条件 | RAM 标签 + CLIP 编码 | 无（纯视觉模型） |
| prompt 参数 | 参与推理 | 接受但忽略（接口兼容） |
| 子模型数 | 4 个（core + CLIP + RAM×2） | 1 个（LightweightUNet） |
| 扩散步数 | 内置在 core_model 中 | DDIM 循环在 runner.py 中 |

---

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

### 2. 训练模型

训练数据需按以下结构组织：

```
data/train/
├── degraded/      # 低质量图像
│   ├── 001.png
│   └── ...
└── gt/            # 对应的 Ground Truth
    ├── 001.png
    └── ...
```

```bash
python scripts/train.py \
    --train_degraded_dir data/train/degraded \
    --train_gt_dir data/train/gt \
    --output_dir weights \
    --epochs 200 --batch_size 4 --lr 1e-4
```

训练过程中自动保存：
- `weights/best_model.pth` — 最低 loss 的 checkpoint
- `weights/checkpoint_epoch_XXXX.pth` — 周期性快照
- `weights/final_model.pth` — 训练结束时的模型

### 3. 导出模型（用于提交）

```bash
# fp32 导出（默认）
python -m src.export --checkpoint weights/best_model.pth

# fp16 导出（速度评测要求，推荐）
python -m src.export --checkpoint weights/best_model.pth --fp16

# 自定义输出路径
python -m src.export --checkpoint weights/best_model.pth --fp16 \
    --output model_dir/your_model.pt
```

导出后 `model_dir/` 目录包含：
```
model_dir/
├── your_model.pt       # TorchScript JIT 模型
└── config.yaml         # 自动生成/更新的配置文件
```

### 4. 批量推理（生成提交用结果图）

```bash
# 处理所有 4K 测试图像
python run.py \
    --checkpoint weights/best_model.pth \
    --input_dir "2/赛题二/测试集" \
    --output_dir output_dir

# 处理单张图像
python run.py \
    --checkpoint weights/best_model.pth \
    --input "2/赛题二/测试集/case1.jpg" \
    --output output_dir/case1.jpg

# 自定义推理参数
python run.py \
    --checkpoint weights/best_model.pth \
    --input_dir "2/赛题二/测试集" \
    --output_dir output_dir \
    --num_steps 4 --tile_size 512 --tile_overlap 64 \
    --device cuda:0
```

### 5. 本地验证（使用验证集）

```bash
# 用验证集评估效果（与 GT 对比）
python run.py \
    --checkpoint weights/best_model.pth \
    --input_dir "2/赛题二/验证集" \
    --output_dir output_dir/val
```

### 6. 测速验证

```bash
# 准备 model_dir（复制 runner.py）
cp runner.py model_dir/runner.py

# 单次推理测试
python runner.py --model_dir model_dir --input "2/赛题二/测试集/case1.jpg"

# 完整 Benchmark（warmup + 10 次计时）
python runner.py --model_dir model_dir --benchmark
```

### 7. 打包提交

```bash
# 确保 model_dir 完整
cp runner.py model_dir/runner.py

# 打包
zip -r my_work.zip output_dir/ model_dir/

# 验证包结构
unzip -l my_work.zip
# 预期输出:
#   output_dir/case1.jpg
#   output_dir/case2.jpg
#   ...
#   output_dir/case100.jpg
#   model_dir/your_model.pt
#   model_dir/config.yaml
#   model_dir/runner.py
```

---

## 代码设计要点

### `runner.py` 自包含设计

提交的 `runner.py` **不依赖 `src/` 中的任何模块**。所有必需的组件（DDIM 调度器、模型加载、推理循环）均内联在单文件中，只依赖 `torch`、`numpy`、`yaml` 等标准包。这确保了提交包的独立性——组委会解压 `my_work.zip` 后可直接 `from runner import Runner`。

### DDIM 一致性保证

`src/pipeline.py`（用于 `run.py` 批量推理）和 `runner.py`（用于速度评测）实现了**完全相同的 DDIM 数学公式**（Song et al. 2021）。同一张图经过两条路径推理，结果在浮点精度范围内一致。这确保了速度评测时的模型行为与质量评测一致。

### fp16 策略

- **质量评测**（`run.py`）：使用 fp32 checkpoint，追求最高增强质量
- **速度评测**（`runner.py`）：支持 fp16 导出和推理，满足比赛公平比较要求
- `export.py --fp16`：一键导出 fp16 模型
- `runner.py` 自动检测加载模型的 dtype 并匹配

---

## 文件依赖关系图

```
config/config.yaml ─────────┬─────────────────────────────┐
                            │                             │
                            ▼                             ▼
                    src/model_loader.py            src/export.py
                            │                             │
                            ▼                             ▼
                     LightweightUNet              TorchScript JIT
                     (eager mode)                 your_model.pt
                            │                             │
                            ▼                             ▼
                     src/pipeline.py               runner.py
                     (DDIM sampling)              (DDIM sampling)
                            │                             │
                            ▼                             ▼
                        run.py                      测速评测
                      (批量推理)                  (512×512 单张)
                            │
                            ▼
                    output_dir/*.jpg
                    (100 张 4K 结果)
```

---

## 当前状态与待办

### ✅ 已完成
- 模型架构：LightweightUNet（~15M 参数，像素空间条件扩散）
- 推理管线：DDIM 采样 + 4K 分块处理
- 训练脚本：DDPM + AMP 混合精度训练
- 导出脚本：TorchScript JIT + fp16 支持
- Runner：与组委会接口完全对齐，自包含零依赖
- 配置：`config.yaml` / `model_dir/config.yaml` 就绪

### ❌ 阻塞项
- **`weights/` 为空** — 尚未训练，无 checkpoint 可用
- **`model_dir/your_model.pt` 不存在** — 需先训练再导出
- **`output_dir/` 为空** — 需批量推理生成 100 张结果图

### 📋 完整提交前检查清单

- [ ] 准备训练数据（低质量 + GT 配对）
- [ ] `python scripts/train.py ...` 训练模型
- [ ] `python -m src.export --checkpoint weights/best_model.pth --fp16` 导出模型
- [ ] `python run.py --checkpoint weights/best_model.pth --input_dir "2/赛题二/测试集" --output_dir output_dir` 生成结果
- [ ] 用验证集检查效果：`python run.py --checkpoint weights/best_model.pth --input_dir "2/赛题二/验证集" --output_dir output_dir/val`
- [ ] `python runner.py --model_dir model_dir --benchmark` 确认推理时延
- [ ] `cp runner.py model_dir/runner.py` 复制 runner
- [ ] `zip -r my_work.zip output_dir/ model_dir/` 打包
- [ ] `unzip -l my_work.zip` 验证包结构

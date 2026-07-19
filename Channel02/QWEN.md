# Channel02 — LightDiffEnhance 轻量扩散 UNet（赛道二：效率优先）

自研轻量条件扩散 UNet（~15M 参数），像素空间扩散模型，专为速度优化。4 步 DDIM 推理，支持 4K 图像分块处理。

## 状态

❌ 未完成 / 阻塞。代码已完整实现，但：
- `weights/` 目录为空（无训练好的 checkpoint）
- `model_dir/your_model.pt` 不存在（需训练后导出）
- `output_dir/` 为空
- 训练数据尚未准备

## 环境

```bash
conda env create -f env.yml   # 环境名: csig6_efficient_diffusion
conda activate csig6_efficient_diffusion
```

核心依赖：PyTorch 2.1.0+cu121, diffusers 0.27.0

## 运行

```bash
# 训练
python scripts/train.py --train_degraded_dir data/train/degraded --train_gt_dir data/train/gt --epochs 200

# 导出竞赛提交格式
python -m src.export --checkpoint weights/best_model.pth --fp16

# 批量推理（质量评估，使用 src/ 模块，fp32）
python run.py --checkpoint weights/best_model.pth --input_dir "2/赛题二/测试集" --output_dir output_dir

# 速度评测（竞赛模式，JIT 模型，fp16）
python runner.py --model_dir model_dir --benchmark
```

## 架构

- **LightweightUNet：** 4 级编码器-解码器 + 跳跃连接，base_channels=64（标准方案为 320），仅瓶颈层使用自注意力
- **条件扩散：** 退化图像与含噪图像拼接为 6 通道输入，模型预测噪声（epsilon-prediction）
- **DDIM 采样：** 4 步推理（确定性，eta=0），线性 beta schedule [0.0001, 0.02]，1000 训练时间步
- **分块处理：** 4K 图像使用 TileProcessor 切分为 512×512 块，64px 重叠，线性羽化混合

## 源码结构

```
Channel02/
├── run.py                 # 批量推理入口（使用 src/ 模块，fp32）
├── runner.py              # 竞赛自包含 runner（内联 DDIM，JIT 模型，fp16）
├── env.yml                # Conda 环境定义
├── config/
│   └── config.yaml        # 模型架构与推理配置
├── src/
│   ├── model.py           # LightweightUNet 架构定义（~15M 参数）
│   ├── pipeline.py        # DDIM 采样管线（DiffusionEnhancePipeline）
│   ├── tile_processor.py  # 4K 分块与羽化混合
│   ├── model_loader.py    # 模型创建/checkpoint 加载
│   ├── export.py          # TorchScript JIT 导出（支持 fp16）
│   └── utils.py           # 图像 I/O、日志、tensor 转换
├── scripts/
│   └── train.py           # DDPM 训练脚本（AMP, 配对数据集, cosine annealing LR）
├── model_dir/
│   └── config.yaml        # 提交目录配置（export 自动生成）
├── 2/                     # 赛方提供文件（测试集、验证集、参考 runner）
│   └── runner.py/
│       └── runner.py      # 官方 OSEDiff 参考 runner（接口规范）
├── output_dir/            # 输出目录（当前为空）
└── weights/               # 训练权重目录（当前为空）
```

## 配置 (`config/config.yaml`)

```yaml
model_channels: 64          # UNet 基础宽度
channel_mult: [1, 2, 4, 4]  # 通道倍增因子
num_inference_steps: 4      # DDIM 推理步数
tile_size: 512              # 分块大小
tile_overlap: 64            # 分块重叠像素
beta_start: 0.0001          # beta schedule 起始值
beta_end: 0.02              # beta schedule 终止值
```

## 竞赛接口规范

`runner.py` 中的 `Runner` 类与官方评测接口兼容：

```python
from runner import Runner
runner = Runner("model_dir")
output = runner.infer(input_tensor)  # (1,3,512,512) in [-1,1] -> (1,3,512,512) in [-1,1]
```

`prompt` 参数可接受但被忽略（纯视觉模型，不依赖文本条件）。

## 双 Runner 设计

| | `run.py` | `runner.py` |
|---|---|---|
| **用途** | 质量评估 | 速度评测 / 竞赛提交 |
| **依赖** | 使用 `src/` 模块 | 自包含（零 src/ 依赖） |
| **精度** | fp32 | fp16（JIT 模型） |
| **DDIM** | `src/pipeline.py` | 内联实现（数学等价） |

两个 runner 实现数学等价的 DDIM 采样，确保结果一致性。

## 提交物

竞赛要求提交 `output_dir/`（增强图像）+ `model_dir/`（JIT 导出模型 + runner.py + config.yaml）。

## ⚠️ 重要注意事项

- 必须先完成训练才能使用。训练需要配对数据集（退化图, ground truth），目前未准备
- `run.py` 和 `runner.py` 的 DDIM 实现必须保持数学等价，修改时注意同步
- 官方参考 runner 使用 RAM 标签 + CLIP 文本条件，本方案不使用文本条件（纯视觉）
- 显存优化：4K 图像通过 TileProcessor 分块处理，512×512 块可直接在 GPU 上推理

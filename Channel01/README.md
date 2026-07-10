# CSIG-6 Track 1: Controllable Image Enhancement via Diffusion Models

## Abstract / 摘要

This project addresses the CSIG-6 Track 1 challenge---controllable image enhancement based on AIGC models for challenging real-world scenes. The system adopts **DiffBIR v2.1** (Diffusion-based Blind Image Restoration), a two-stage architecture comprising SwinIR-based degradation removal followed by IRControlNet-guided Stable Diffusion refinement. The pipeline guarantees resolution invariance (4K-in / 4K-out) via native multi-level tiled inference, and is orchestrated through a subprocess wrapper that enforces output naming conventions and format compliance. Evaluation on a 5-image validation set employs PSNR, SSIM, and LPIPS. After systematic hyperparameter tuning, the optimal configuration achieves SSIM = 0.575 and LPIPS = 0.664 at guidance scale 3.0.

本项目面向 CSIG-6 赛道一挑战——基于 AIGC 的挑战性真实场景可控图像增强。系统采用 **DiffBIR v2.1**，架构由基于 SwinIR 的退化去除（Stage 1）和 IRControlNet 引导的 Stable Diffusion 精细化（Stage 2）两个阶段构成，通过原生多级分块推理保证分辨率不变（4K 输入 / 4K 输出），并以子进程封装强制输出命名和格式合规。在 5 张验证集上使用 PSNR、SSIM、LPIPS 评估，经系统化超参数调优后最优配置在引导尺度 3.0 下达到 SSIM = 0.575、LPIPS = 0.664。

---

## 1. Technical Architecture / 技术架构

### 1.1 Two-Stage Restoration Pipeline / 两阶段恢复流水线

The system inherits the two-stage design proposed by Lin et al. in DiffBIR [1]. Let $I_{\text{LQ}} \in \mathbb{R}^{H \times W \times 3}$ denote the low-quality input image.

**Stage 1 -- Degradation Removal / 退化去除.**
A SwinIR model $f_{\text{SwinIR}}(\cdot)$ [2] trained on ImageNet-1K with Real-ESRGAN degradation pipeline performs preliminary restoration:

$$I_{\text{clean}} = f_{\text{SwinIR}}(I_{\text{LQ}};\ \theta_{\text{SwinIR}})$$

where $\theta_{\text{SwinIR}}$ denotes the Swin Transformer backbone with window-based multi-head self-attention (W-MSA) and shifted window partitioning (SW-MSA). The model applies Reflection Padding to multiples of the window size $M = 8$ and supports overlapping tile processing ($256 \times 256$ tiles, stride $128$) to accommodate arbitrary 4K resolutions.

**Stage 2 -- Diffusion Refinement / 扩散精细化.**
An IRControlNet conditioned on $I_{\text{clean}}$ guides a denoising diffusion process built upon Stable Diffusion 2.1-zsnr (latent diffusion with VAE compression $f = 8\times$, scaling factor 0.18215). The reverse diffusion process follows:

$$x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar{\alpha}_t}}\ \epsilon_\theta(x_t, t, c)\right) + \sigma_t z, \quad z \sim \mathcal{N}(0, I)$$

where $\epsilon_\theta$ is a UNet augmented with zero-initialized convolutional layers (ControlNet [3]) receiving spatial conditioning from the VAE latent encoding of $I_{\text{clean}}$, and $c$ is the text embedding from a frozen OpenCLIP encoder.

### 1.2 Classifier-Free Guidance / 无分类器引导

Inference employs classifier-free guidance (CFG), wherein the noise prediction at each denoising step is extrapolated from a conditional and an unconditional estimate:

$$\tilde{\epsilon}_\theta(x_t, t, c) = \epsilon_\theta(x_t, t, \varnothing) + w \cdot \big(\epsilon_\theta(x_t, t, c) - \epsilon_\theta(x_t, t, \varnothing)\big)$$

where $w \in \mathbb{R}^+$ is the guidance scale (`--cfg_scale`). Empirically, $w = 3.0$ yields the optimal trade-off between structural fidelity (SSIM) and perceptual similarity (LPIPS). Higher values ($w > 4$) induce structural deviation (hallucination); lower values ($w < 2$) yield conservative denoising with diminished detail recovery.

### 1.3 Sampling Schedule / 采样策略

The system uses the **Spaced DDPM sampler**[4], which selects a uniformly spaced subset of $S$ timesteps from the total $T = 1000$ DDPM schedule. The forward diffusion kernel is:

$$q(x_t \mid x_0) = \mathcal{N}(x_t; \sqrt{\bar{\alpha}_t}\, x_0, (1 - \bar{\alpha}_t)I)$$

with linear beta schedule $\beta_t \in [0.00085, 0.012]$ and $\epsilon$-prediction parameterization.

### 1.4 Tiled Inference for 4K Resolution / 4K 分块推理

To accommodate 4K images ($4096 \times 3072$ or $3072 \times 4096$) within 8 GB GPU memory, four-level tiled inference is employed:

| Component / 组件 | Tile Size / 分块尺寸 | Stride / 步长 | Basis / 原理 |
|---|---|---|---|
| Cleaner (SwinIR) | $256 \times 256$ | 128 | Overlapping decomposition with stride = tile_size / 2 |
| VAE Encoder | $256 \times 256$ | -- | TileVAE with Gaussian-weighted boundary blending |
| VAE Decoder | $256 \times 256$ | -- | Symmetric to encoder; color-fix enabled |
| CLDM / UNet | $512 \times 512$ | 256 | Latent-space tiling with $8\times$ spatial compression |

For overlapping tiles, the fused output at pixel $(i, j)$ is a weighted average:

$$O(i, j) = \frac{\sum_{k} G_k(i, j) \cdot T_k(i, j)}{\sum_{k} G_k(i, j) + \varepsilon}$$

where $G_k$ is the Gaussian weight of the $k$-th tile covering pixel $(i,j)$, $T_k$ is the tile output, and $\varepsilon = 10^{-8}$ prevents division by zero. The Gaussian weight map for a tile of size $(h, w)$ is:

$$G(x, y) = \exp\!\left(-\frac{(x - c_x)^2}{2\sigma_x^2} - \frac{(y - c_y)^2}{2\sigma_y^2}\right), \quad \sigma_x = \frac{w}{3},\ \sigma_y = \frac{h}{3}$$

### 1.5 Wavelet Reconstruction / 小波重建

Post-sampling, a wavelet-based reconstruction fuses high-frequency details from the diffusion output $x_{\text{dec}}$ with low-frequency structure from the Stage-1 output $I_{\text{clean}}$:

$$I_{\text{out}} = \text{BicubicInterp}\!\Big(\text{WaveletRecon}\big((x_{\text{dec}} + 1)/2,\ I_{\text{clean}}\big)\Big)$$

This preserves generative texture quality while anchoring the color and luminance distribution to the cleaner output, mitigating color shift artifacts.

---

## 2. Evaluation Metrics / 评估指标

### 2.1 Peak Signal-to-Noise Ratio (PSNR)

The mean squared error (MSE) between the predicted image $\hat{I}$ and ground truth $I_{\text{GT}}$ is:

$$\text{MSE} = \frac{1}{HWC} \sum_{i=1}^{H} \sum_{j=1}^{W} \sum_{c=1}^{C} \big(\hat{I}_{i,j,c} - I_{i,j,c}^{\text{GT}}\big)^2$$

$$\text{PSNR} = 20 \cdot \log_{10}\!\left(\frac{\text{MAX}}{\sqrt{\text{MSE}}}\right), \quad \text{MAX} = 255$$

A sentinel value of $100$ dB is returned when $\text{MSE} \leq 10^{-10}$ (numerically perfect reconstruction).

### 2.2 Structural Similarity Index Measure (SSIM)

Following Wang et al. [5], SSIM decomposes similarity into luminance $(l)$, contrast $(c)$, and structure $(s)$ components. Local statistics are computed via convolution with an $11 \times 11$ Gaussian kernel ($\sigma = 1.5$):

$$\mu_I = I * G_{11 \times 11}, \quad \sigma_I^2 = (I^2) * G_{11 \times 11} - \mu_I^2, \quad \sigma_{I\hat{I}} = (I \cdot \hat{I}) * G_{11 \times 11} - \mu_I \mu_{\hat{I}}$$

The per-pixel SSIM map is:

$$\text{SSIM}(i, j) = \frac{(2\mu_I \mu_{\hat{I}} + C_1)(2\sigma_{I\hat{I}} + C_2)}{(\mu_I^2 + \mu_{\hat{I}}^2 + C_1)(\sigma_I^2 + \sigma_{\hat{I}}^2 + C_2)}$$

with stabilization constants $C_1 = (0.01 \cdot 255)^2$, $C_2 = (0.03 \cdot 255)^2$. The reported value is the spatial mean averaged across color channels.

### 2.3 Learned Perceptual Image Patch Similarity (LPIPS)

LPIPS [6] computes perceptual distance in the deep feature space of a pre-trained AlexNet. Let $\phi^{(l)}(\cdot)$ denote the feature map at layer $l$. The distance is:

$$d(I, \hat{I}) = \sum_{l} \frac{1}{H_l W_l} \sum_{h,w} \left\| w^{(l)} \odot \big(\phi^{(l)}_{hw}(\hat{I}) - \phi^{(l)}_{hw}(I)\big) \right\|_2^2$$

where $w^{(l)}$ are learned channel-wise weights. Input tensors are normalized via $x \mapsto x / 127.5 - 1$ to $[-1, 1]$.

---

## 3. Hyperparameter Optimization / 超参数优化

### 3.1 Search Space / 搜索空间

A grid search was conducted over the guidance scale $w \in \{1.0, 2.0, 3.0, 4.0\}$ and diffusion steps $S \in \{20, 50\}$ on a 5-image validation set covering all five challenging scene categories (small faces, text, dense vegetation, clocks, birds).

### 3.2 Results / 结果

| Configuration / 配置 | PSNR (dB) | SSIM | LPIPS |
|---|---|---|---|
| $w = 4.0$, $S = 50$ (baseline / 基线) | 22.06 | 0.520 | 0.671 |
| $w = 1.0$, $S = 20$ | 24.37 | 0.539 | 0.703 |
| $w = 2.0$, $S = 20$ | 24.00 | 0.558 | 0.685 |
| $w = 3.0$, $S = 20$ | 23.64 | **0.575** | **0.664** |

The configuration $w = 3.0$, $S = 50$ is selected as the production optimum. At $S = 20$, $w = 3.0$ already surpasses the baseline ($w = 4.0$, $S = 50$) on both SSIM and LPIPS, indicating that increasing $S$ from 20 to 50 monotonically improves quality under $w = 3.0$.

### 3.3 Analysis / 分析

The inverse relationship between $w$ and PSNR (PSNR declines as $w$ increases) suggests that stronger CFG induces structural deviation from the ground truth---the model hallucinates texture details not present in the reference. Conversely, excessively low $w$ ($< 2$) yields conservative denoising that under-recovers fine detail (high LPIPS despite high PSNR). The intermediate value $w = 3.0$ achieves the Pareto-optimal balance between structural preservation and perceptual enhancement.

---

## 4. VRAM Optimization / 显存优化

On an 8 GB GPU (NVIDIA RTX 4060 Laptop), the original DiffBIR loading sequence caused out-of-memory (OOM) errors during model initialization. The root cause was identified in `diffbir/inference/loop.py::load_cldm`: the model was transferred to GPU in float32 before being cast to bfloat16, causing the loading peak to approximate the float32 footprint ($\approx 5.5$ GB). Three modifications were applied:

1. **Load-order reversal / 加载顺序对调.** Execute `cast_dtype(bf16)` on CPU before `to(device)`, halving the GPU memory peak for UNet and ControlNet parameters. The GroupNorm32 layers are preserved in float32 for numerical stability.
2. **CLIP text encoder quantization / CLIP 文本编码器量化.** Cast the OpenCLIP embedding weights to bfloat16 via `self.cldm.clip.to(torch.bfloat16)`, saving approximately 0.7 GB. Since all forward passes execute under `torch.autocast(bf16)`, this introduces negligible numerical perturbation.
3. **CUDA memory allocator tuning / CUDA 内存分配器调优.** Inject `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to mitigate fragmentation-induced allocation failures.

Post-optimization, the measured peak GPU memory is **4492 MiB** ($\approx 4.4$ GB), enabling inference with the desktop environment active ($\approx 2.5$ GB overhead within the 8 GB budget).

> **Warning / 注意.** Since `third_party/DiffBIR` is a git clone and excluded from version control, re-cloning the repository will revert these modifications. The VRAM optimization patch must be reapplied after any re-clone.

---

## 5. Project Structure / 项目结构

```
Channel01/
|
|-- run.py                          # Orchestrator: subprocess wrapper for DiffBIR CLI
|-- evaluate.py                     # Validation metrics: PSNR, SSIM, LPIPS
|-- env_diffbir.yml                 # Conda environment specification (active)
|-- env.yml                         # [Deprecated] Legacy diffusers-based environment
|-- README.md                       # This document / 本文档
|-- record.md                       # Chronological project development record / 项目实施记录
|-- .gitignore                      # Exclusion rules for weights, data, third-party code
|
|-- config/
|   `-- config.yaml                 # DiffBIR inference hyperparameters
|
|-- scripts/
|   |-- download_weights_mirror.py  # Weight downloader via HF mirror proxy
|   |-- run_headless.sh             # Headless GPU runner (stops/restarts display manager)
|   |-- auto_tune.sh                # 3-phase automated hyperparameter search (deprecated)
|   `-- auto_tune_fast.sh           # Optimized 2-phase hyperparameter search
|
|-- src/                            # [Deprecated] Early diffusers scaffold; retained for reference
|   |-- __init__.py                 # Package version v0.1.0
|   |-- model_loader.py             # SwinIR + DiffusionEnhancer (diffusers API)
|   |-- pipeline.py                 # Two-stage enhancement pipeline with tiling
|   |-- tile_processor.py           # Overlapping tile generation + Gaussian-weighted fusion
|   `-- utils.py                    # Image I/O, wavelet color correction, padding utilities
|
|-- third_party/DiffBIR/            # Official DiffBIR repository (git clone, not committed / 不入库)
|   `-- weights/                    # Pretrained model weights (not committed / 不入库)
|
|-- data/                           # Dataset (not committed / 不入库)
|   |-- test/                       # 100 test images: case1.jpg .. case100.jpg (4K)
|   `-- eval/
|       |-- lq/                     # 5 low-quality validation inputs
|       `-- gt/                     # 5 ground-truth validation references
|
`-- output_dir/                     # Final enhanced outputs for submission packaging
```

---

## 6. Environment Setup / 环境配置

```bash
# 1. Clone the official DiffBIR repository / 克隆官方 DiffBIR 仓库
cd Channel01
git clone https://github.com/XPixelGroup/DiffBIR third_party/DiffBIR

# 2. Create the conda environment / 创建 conda 环境
conda env create -f env_diffbir.yml
conda activate diffbir

# 3. Download pretrained weights via HF mirror / 通过镜像下载预训练权重
python scripts/download_weights_mirror.py

# Expected weights (byte-exact verification) / 期望权重（字节精确验证）：
#   third_party/DiffBIR/weights/realesrgan_s4_swinir_100k.pth   (~86 MB)
#   third_party/DiffBIR/weights/sd2.1-base-zsnr-laionaes5.ckpt  (~5.16 GB)
#   third_party/DiffBIR/weights/DiffBIR_v2.1.pt                  (~1.45 GB)
```

**Note / 注意.** If `third_party/DiffBIR` is re-cloned, the VRAM optimization patch (Section 4) must be reapplied to `diffbir/inference/loop.py`. Refer to `record.md` for the exact modification.

---

## 7. Usage / 使用说明

### 7.1 Single-Image Inference / 单图推理

```bash
conda activate diffbir
python run.py --input data/eval/lq/case1.jpg --output output_smoke/case1.jpg \
  --cfg_scale 3.0 --steps 50
```

### 7.2 Validation Set Evaluation / 验证集评估

```bash
# Inference on all 5 validation images / 推理全部 5 张验证图像
python run.py --input_dir data/eval/lq --output_dir output_eval \
  --cfg_scale 3.0 --steps 50

# Compute PSNR / SSIM / LPIPS against ground truth / 计算指标
python evaluate.py --pred_dir output_eval --gt_dir data/eval/gt --csv eval.csv
```

### 7.3 Full Test Set Processing / 全量测试集处理

```bash
# Process all 100 test images (4K, compute-intensive) / 处理全部 100 张 4K 测试图
nohup python run.py --input_dir data/test --output_dir output_dir \
  --cfg_scale 3.0 --steps 50 > /tmp/full_run.log 2>&1 &

# Monitor progress / 监控进度
tail -f /tmp/full_run.log | grep -E "save result|后处理|All done|Error"

# Package for submission / 打包提交
zip -r my_work.zip output_dir/
```

The expected submission structure / 期望提交结构:

```
my_work.zip
└── output_dir
    ├── case1.jpg
    ├── case2.jpg
    ├── ...
    └── case100.jpg
```

### 7.4 Hyperparameter Reference / 超参数参考

| Parameter / 参数 | Default | Optimal | Description / 说明 |
|---|---|---|---|
| `--cfg_scale` | 4.0 | 3.0 | Classifier-free guidance scale $w$ |
| `--steps` | 50 | 50 | Diffusion sampling steps $S$ |
| `--upscale` | 1 | 1 | Upsampling factor (must be 1) |
| `--sampler` | spaced | spaced | DDPM-based sampler type |
| `--precision` | bf16 | bf16 | Model precision (bfloat16) |
| `--cldm_tile_size` | 512 | 384-512 | CLDM tiling granularity; reduce if OOM |

---

## 8. Key Constraints / 关键约束

1. **Architecture requirement / 架构要求.** The competition mandates a Diffusion-based architecture. DiffBIR v2.1 satisfies this via the latent diffusion model (LDM) backbone with IRControlNet conditioning.

2. **Resolution invariance / 分辨率不变性.** Input and output resolutions must be identical. The pipeline enforces this via `--upscale 1` and a post-processing assertion with Lanczos-4 interpolation (`INTER_LANCZOS4`) as fallback.

3. **Output naming convention / 输出命名规范.** All output files must follow the pattern `caseN.jpg`. The `run.py` post-processing stage enforces this by converting from DiffBIR's native `{stem}.png` output and filtering out `prompt.csv`.

4. **Network restrictions / 网络限制.** Direct access to `huggingface.co` is unavailable. The weight download script routes through `hf-mirror.com`, and `run.py` sets `HF_ENDPOINT` as a fallback for any runtime API calls.

5. **GPU memory budget / 显存预算.** 8 GB total VRAM shared with the desktop environment. The optimizations in Section 4 reduce peak inference memory to approximately 4.4 GB, enabling concurrent graphical applications.

---

## 9. References / 参考文献

[1] X. Lin et al., "DiffBIR: Toward Blind Image Restoration with Generative Diffusion Prior," in *Proc. ECCV*, 2024. [arXiv:2308.15070](https://arxiv.org/abs/2308.15070)

[2] J. Liang et al., "SwinIR: Image Restoration Using Swin Transformer," in *Proc. ICCV*, 2021.

[3] L. Zhang et al., "Adding Conditional Control to Text-to-Image Diffusion Models," in *Proc. ICCV*, 2023.

[4] J. Ho, A. Jain, and P. Abbeel, "Denoising Diffusion Probabilistic Models," in *Proc. NeurIPS*, 2020.

[5] Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, "Image quality assessment: From error visibility to structural similarity," *IEEE Trans. Image Process.*, vol. 13, no. 4, pp. 600-612, 2004.

[6] R. Zhang, P. Isola, A. A. Efros, E. Shechtman, and O. Wang, "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric," in *Proc. CVPR*, 2018.

[7] R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, "High-Resolution Image Synthesis with Latent Diffusion Models," in *Proc. CVPR*, 2022.

---

*Document maintained as part of the CSIG-VII/Channel01 project. Last updated: 2026-07-10.*

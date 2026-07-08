# CSIG-6 赛道一 项目实施记录（record.md）

> 记录截至 2026-07-08。按时间顺序记载从接手项目到环境/权重就绪的全过程、遇到的问题与解决方案。

---

## 阶段 0：项目盘点

- 项目：`CSIG-VII/Channel01`，赛题"基于 AIGC 的可控图像增强"，要求 **Diffusion 架构**、4K 分辨率不变、按有参考/无参考指标评分。
- 初始代码：一套基于 **diffusers** 的骨架（`src/model_loader.py`、`src/pipeline.py`、`src/tile_processor.py`、`src/utils.py`），声称走 DiffBIR 路线。

## 阶段 1：数据就位

赛题源文件位于 `/home/legion/Downloads/赛题一/赛题一/`，含验证集与测试集。放入项目：

```
data/
├── test/            # 测试集 100 张 caseN.jpg（4K，71 横 / 29 竖）→ 提交对象
└── eval/
    ├── lq/          # 验证集低质输入 case1~5.jpg
    └── gt/          # 验证集参考图 case1~5.jpg（本地评分）
```

- 验证集原为 `caseN_lq.jpg` / `caseN_gt.jpg`，拆分为 `lq/` 与 `gt/` 两目录并对齐文件名。

## 阶段 2：新增验证集评估脚本

- 新建 `evaluate.py`：计算 **PSNR / SSIM / LPIPS**（对齐 env 里的 lpips 依赖），支持逐图 CSV 导出，用于验证集调参。

## 阶段 3：诊断——原 diffusers 骨架不可用

运行 `python run.py --download_weights` 报下载失败。逐层排查，发现 **4 个问题**：

1. **网络**：`huggingface.co` 直连被墙，仅 `hf-mirror.com` 镜像可达。
2. **仓库 id 错误**：代码写 `lixiang/diffbir`（不存在），真仓库是 `lxq007/DiffBIR-v2`。
3. **路径拼接 bug**：`download_weights` 把权重落到 `weights/weights/...`。
4. **格式不匹配（致命）**：真 DiffBIR 权重是**原版 LDM 格式** `.pth/.ckpt`，而 `model_loader.py` 用 diffusers 的 `ControlNetModel.from_pretrained` / `StableDiffusion...Pipeline`，**加载不了**；且官方 DiffBIR 根本不依赖 diffusers。

**结论**：diffusers 骨架是错误技术栈。经与用户确认，决定**集成官方 DiffBIR**。

## 阶段 4：调研官方 DiffBIR（已核实源码）

- 官方仓库 `XPixelGroup/DiffBIR`，**无 Python 库 API，只有 CLI `inference.py`** → 采用 **subprocess 封装**。
- **选 v2.1**：`--version v2.1 --task sr` 的三份权重全在 `lxq007/DiffBIR-v2`（镜像可达）；v2 需被墙的 stabilityai SD base + github BSRNet，不选。
- 权重下载机制：`load_file_from_url(url, model_dir="weights")` 直连**硬编码 huggingface.co URL**，`HF_ENDPOINT` 镜像**不重定向裸 URL** → 必须**预置权重**到 `weights/<basename>` 跳过下载。
- 输出：loop.py 存 `{stem}.png` + `prompt.csv` → 封装层需转 `caseN.jpg` 并排除 csv。
- `--upscale 1` 保证分辨率不变；原生四级分块支持 4K；依赖 torch 2.2.2+cu118、**无 diffusers**。

## 阶段 5：代码实施

| 文件 | 改动 |
|------|------|
| `third_party/DiffBIR/` | `git clone` 官方仓库（浅克隆） |
| `.gitignore` | 忽略 `third_party/`、`weights/`、`data/`、`output*/`、`*.zip` 等 |
| `scripts/download_weights_mirror.py` | 新建：用 hf-mirror 下三份 v2.1 权重到 DiffBIR 的 `weights/`，带大小校验 |
| `run.py` | **重写**为编排器：subprocess 调 `inference.py` + PNG→JPG 后处理 + 分辨率断言 + 单张/批量模式；config/命令行参数合并 |
| `config/config.yaml` | 重构为 DiffBIR 参数（version/task/upscale/sampler/steps/cfg_scale/precision + 四组 tile 尺寸） |
| `env_diffbir.yml` | 新建：引用官方 requirements 的独立 conda 环境 |
| `src/*.py`、旧 `env.yml` | 加 `[已废弃 DEPRECATED]` 文件头（保留不删） |
| `README.md` | 全面更新为新流程 |
| `evaluate.py` | 保留复用 |

- 所有脚本通过 `py_compile` 语法检查；`run.py --dry_run` 验证命令拼装、config 合并、单张/批量路径均正确。

## 阶段 6：环境创建 + 权重下载（步骤 1 & 2）

并行启动两后台任务，过程中排除两个坑：

### 权重下载
- 首次用 `huggingface_hub` 下载：小文件 `realesrgan_s4_swinir_100k.pth`(86M) 成功；两大文件失败（`sd2.1` **BrokenPipe**、`DiffBIR_v2.1` **SSL 弱证书**）。
- 改用 **`curl -L -C - --retry`** 直连 CDN 续传，两大文件下载成功。

### 环境创建
- `conda env create -f env_diffbir.yml` 的 pip 阶段报 **`[Errno 28] 设备上没有空间`**（磁盘满）→ torch 半装损坏。
- **清理缓存**回收 ~11G（`~/.cache/pip` 6.4G + `~/.cache/huggingface` 4.0G）。
- 卸载损坏 torch，`pip install --no-cache-dir -r requirements.txt` **重装修复**成功。

## 当前状态（就绪）

- ✅ **diffbir 环境**：torch 2.2.2+cu118，CUDA 可用，**RTX 4060 Laptop（8G 显存）**；xformers/lpips/transformers 等齐全。
- ✅ **三份权重**字节精确：`DiffBIR_v2.1.pt`(1.45G)、`sd2.1-base-zsnr-laionaes5.ckpt`(5.16G)、`realesrgan_s4_swinir_100k.pth`(86M)，位于 `third_party/DiffBIR/weights/`。
- ✅ 磁盘 23G 可用。

## 下一步

1. **单图冒烟测试**（验证链路 + 显存，8G 偏紧）：
   ```bash
   conda activate diffbir
   python run.py --input data/eval/lq/case1.jpg --output output_smoke/case1.jpg --steps 20 --cldm_tile_size 384
   ```
   若 OOM，继续调小 `--cldm_tile_size`（384→256）。
2. **验证集调参**：`run.py` 处理 `data/eval/lq` → `evaluate.py` 对比 `data/eval/gt` 看 PSNR/SSIM/LPIPS。
3. **全测试集**：`python run.py --input_dir data/test --output_dir output_dir`。
4. **打包**：`zip -r my_work.zip output_dir/`。

## 阶段 7：显存优化（压到 5GB 以下，8G 桌面可跑）

首次单图冒烟测试在**加载阶段 OOM**：`cldm.eval().to(device)` 把整套模型以 fp32 搬上 GPU（峰值 >5.5GB），随后才转 bf16。桌面 GUI 占 ~2.5GB，8G 装不下。

**三处改动**（`third_party/DiffBIR` 为 git 克隆、不入库，直接改源）：

1. **`diffbir/inference/loop.py::load_cldm`（主因）**：把 `cast_dtype(bf16)` 提到 `.to(device)` **之前**——先在 CPU 完成 dtype 转换再整体搬 GPU，加载峰值直接减半。数值与原实现一致（unet/controlnet 走 bf16，GroupNorm32 仍 fp32）。
2. **同处，CLIP 转 bf16**：CLIP 文本编码器原保持 fp32（~1.3GB），而推理时它始终在 `torch.autocast(bf16)` 下前向，权重转 bf16 对结果基本无影响，再省 ~0.7GB。用 `.to(dtype)`（只转浮点）而非 `.type()`。
3. **`run.py` 子进程 env**：注入 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 抗碎片。

**实测结果**（case1，20 步，`--cldm_tile_size 384`，桌面未关）：
- 显存峰值 **4492 MiB ≈ 4.4GB**（原 >5.5GB OOM）→ ✅ 稳在 5GB 以下。
- 输出 `output_smoke/case1.jpg`，输入 4096×3072 → 输出 4096×3072，分辨率不变。
- 全链路通过：Stage1 → 采样 → Tiled VAE 解码 → PNG→JPG。

> 辅助脚本 `scripts/run_headless.sh`（停桌面跑）仍保留作为极端兜底，但当前已无需停桌面。

## 关键约束备忘

- 显存仅 8G，4K 推理需靠分块；经阶段 7 优化后峰值 ~4.4GB，桌面开着也能跑，无需停 GUI。
- HF 直连被墙：权重走 hf-mirror + curl 续传；已预置，无需再下。
- 输出必须 `caseN.jpg`、分辨率与输入一致（run.py 已内置断言）。

#!/usr/bin/env python3
"""
镜像预下载 DiffBIR v2.1 权重。

背景：DiffBIR 的 inference 用 torch.hub 直连硬编码的 https://huggingface.co URL
下载权重（diffbir/utils/common.py: load_file_from_url），而 HF 直连在国内被墙，
且裸 URL 下载不吃 HF_ENDPOINT 镜像环境变量。因此这里用 huggingface_hub 的 API
（尊重 endpoint 参数）从 hf-mirror.com 预取，落到 DiffBIR 期望的 weights/ 目录，
文件名保持 basename，命中 load_file_from_url 的 `os.path.exists` 检查后即跳过下载。

v2.1 + task=sr 需要三份权重（全部位于 lxq007/DiffBIR-v2，镜像可达）：
  - realesrgan_s4_swinir_100k.pth   (~90 MB)   Stage-1 SwinIR 退化去除
  - sd2.1-base-zsnr-laionaes5.ckpt  (~5.16 GB) 基座 Stable Diffusion 2.1-zsnr
  - DiffBIR_v2.1.pt                 (~1.45 GB) Stage-2 IRControlNet

用法：
    python scripts/download_weights_mirror.py
    python scripts/download_weights_mirror.py --weights_dir third_party/DiffBIR/weights
    HF_ENDPOINT=https://hf-mirror.com python scripts/download_weights_mirror.py
"""

import argparse
import os
import sys

# lxq007/DiffBIR-v2 仓库内的文件名（basename 必须与 MODELS dict 里 URL 的 basename 一致）
REPO_ID = "lxq007/DiffBIR-v2"
DEFAULT_ENDPOINT = "https://hf-mirror.com"

# 文件名 -> (角色说明, 期望大小下限 MB) 用于下载后校验
V21_FILES = {
    "realesrgan_s4_swinir_100k.pth": ("Stage-1 SwinIR", 50),
    "sd2.1-base-zsnr-laionaes5.ckpt": ("Base SD2.1-zsnr", 4000),
    "DiffBIR_v2.1.pt": ("Stage-2 IRControlNet", 1000),
}

# v2（备选，非默认）：注意 sd_v2.1 与 BSRNet 不在此仓库/被墙，此处仅列可镜像获取的
V2_FILES = {
    "v2.pth": ("Stage-2 IRControlNet (v2)", 1000),
}


def human(nbytes: int) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if nbytes < 1024:
            return f"{nbytes:.1f}{unit}"
        nbytes /= 1024
    return f"{nbytes:.1f}TB"


def download(weights_dir: str, endpoint: str, version: str) -> int:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("ERROR: 需要 huggingface_hub，请先 pip install huggingface_hub", file=sys.stderr)
        return 1

    # huggingface_hub 的 API 尊重 HF_ENDPOINT；这里显式设置以走镜像
    os.environ.setdefault("HF_ENDPOINT", endpoint)
    os.makedirs(weights_dir, exist_ok=True)

    files = V21_FILES if version == "v2.1" else V2_FILES
    print(f"目标目录: {os.path.abspath(weights_dir)}")
    print(f"镜像 endpoint: {os.environ['HF_ENDPOINT']}")
    print(f"版本: {version}，共 {len(files)} 份权重\n")

    failed = []
    for fname, (role, min_mb) in files.items():
        dst = os.path.join(weights_dir, fname)
        if os.path.exists(dst) and os.path.getsize(dst) >= min_mb * 1024 * 1024:
            print(f"[跳过] {fname} 已存在 ({human(os.path.getsize(dst))}) - {role}")
            continue

        print(f"[下载] {fname} - {role} ...")
        try:
            # 直接下到 weights_dir（basename），不建子目录
            path = hf_hub_download(
                repo_id=REPO_ID,
                filename=fname,
                local_dir=weights_dir,
                local_dir_use_symlinks=False,
                endpoint=os.environ["HF_ENDPOINT"],
            )
            size = os.path.getsize(path)
            # hf_hub_download 可能建 .cache 或保持原名；确保最终在 weights_dir/fname
            if os.path.abspath(path) != os.path.abspath(dst) and os.path.exists(path):
                os.replace(path, dst)
                size = os.path.getsize(dst)
            if size < min_mb * 1024 * 1024:
                print(f"  ! 警告: {fname} 大小 {human(size)} 小于预期 {min_mb}MB，可能半包")
                failed.append(fname)
            else:
                print(f"  ok -> {dst} ({human(size)})")
        except Exception as e:
            print(f"  ! 下载失败: {e}")
            failed.append(fname)

    print("\n" + "=" * 56)
    if failed:
        print(f"以下权重未完成，请重试或手动下载: {failed}")
        print(f"手动: HF_ENDPOINT={endpoint} huggingface-cli download {REPO_ID} \\")
        print(f"        {' '.join(failed)} --local-dir {weights_dir}")
        return 1
    print("全部权重就绪。")
    return 0


def main():
    parser = argparse.ArgumentParser(description="镜像预下载 DiffBIR 权重")
    parser.add_argument(
        "--weights_dir",
        default="third_party/DiffBIR/weights",
        help="权重落盘目录（须为 DiffBIR 的 weights/，默认 third_party/DiffBIR/weights）",
    )
    parser.add_argument(
        "--endpoint",
        default=DEFAULT_ENDPOINT,
        help=f"HF 镜像 endpoint（默认 {DEFAULT_ENDPOINT}）",
    )
    parser.add_argument(
        "--version",
        default="v2.1",
        choices=["v2.1", "v2"],
        help="下载哪个版本的权重（默认 v2.1）",
    )
    args = parser.parse_args()
    sys.exit(download(args.weights_dir, args.endpoint, args.version))


if __name__ == "__main__":
    main()

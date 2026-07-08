#!/usr/bin/env bash
# 在 TTY(Ctrl+Alt+F3 登录后) 运行：停掉图形桌面腾出 ~1.5G 显存跑 DiffBIR，跑完自动恢复桌面。
# 用法：
#   bash scripts/run_headless.sh                     # 默认单图冒烟测试
#   bash scripts/run_headless.sh --input_dir data/eval/lq --output_dir output_eval --steps 50
#   RESTORE_GUI=0 bash scripts/run_headless.sh ...   # 跑完不自动拉起桌面(想连着跑多轮时)
set -u

PROJ="/home/legion/CSIG-VII/Channel01"
CONDA_SH="/home/legion/anaconda3/etc/profile.d/conda.sh"
RESTORE_GUI="${RESTORE_GUI:-1}"

restore_gui() {
  if [ "$RESTORE_GUI" = "1" ]; then
    echo ">> 恢复图形桌面 (systemctl start gdm) ..."
    sudo systemctl start gdm || echo "!! 恢复桌面失败，可手动 sudo systemctl start gdm"
  else
    echo ">> RESTORE_GUI=0，保持无桌面。手动恢复：sudo systemctl start gdm"
  fi
}
trap restore_gui EXIT

echo ">> 停止图形桌面 (systemctl stop gdm) 以释放显存 ..."
sudo systemctl stop gdm
sleep 2
nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv

echo ">> 激活 conda 环境 diffbir ..."
# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate diffbir

cd "$PROJ" || { echo "!! 找不到项目目录 $PROJ"; exit 1; }

# 默认参数：单图冒烟测试；把命令行参数原样透传给 run.py 可覆盖
if [ "$#" -eq 0 ]; then
  set -- --input data/eval/lq/case1.jpg --output output_smoke/case1.jpg --steps 20 --cldm_tile_size 384
fi

echo ">> 运行: python run.py $*"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python run.py "$@"
RC=$?
echo ">> run.py 退出码: $RC"
exit $RC

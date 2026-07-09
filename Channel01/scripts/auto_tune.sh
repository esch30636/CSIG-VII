#!/usr/bin/env bash
# 全自动 DiffBIR v2.1 调参脚本
# 阶段:
#   1) cfg_scale 网格 (1.0, 2.0, 3.0, 4.0) @ steps=50
#   2) steps 精细 (20, 30, 50) @ best cfg
#   3) seed 稳定性 (3 seeds) @ best combo
# 输出: tune_results.csv (每个组合的平均 + 逐图), tune_summary.txt (排名)
set -euo pipefail

PROJ="/home/legion/CSIG-VII/Channel01"
PY="/home/legion/anaconda3/envs/diffbir/bin/python"
cd "$PROJ"
RESULTS="$PROJ/tune_results.csv"
SUMMARY="$PROJ/tune_summary.txt"
> "$RESULTS"

run_combo() {
  local tag="$1" outdir="$2"; shift 2
  echo "=== $(date +%H:%M:%S) $tag ==="
  START=$(date +%s)
  $PY run.py --input_dir data/eval/lq --output_dir "$outdir" "$@"
  CSV="${outdir}.csv"
  $PY evaluate.py --pred_dir "$outdir" --gt_dir data/eval/gt --csv "$CSV" 2>&1 | tail -7
  # 解析平均值行
  local avg
  avg=$($PY -c "
import csv, sys
with open(sys.argv[1]) as f:
    rows = list(csv.reader(f))
print(rows[-1][0], rows[-1][1], rows[-1][2], rows[-1][3])" "$CSV")
  echo "$tag,$avg" >> "$RESULTS"
  ELAPSED=$(( $(date +%s) - START ))
  echo "  --> $tag done in ${ELAPSED}s: $avg"
  echo
}

# ===== 阶段 1: cfg_scale 网格 =====
echo "========== 阶段 1: cfg_scale 网格 (steps=50) ==========" | tee -a "$RESULTS"
for cfg in 1.0 2.0 3.0 4.0; do
  tag="cfg${cfg}_s50"
  run_combo "$tag" "tune_${tag}" --cfg_scale "$cfg" --steps 50
done

# 找出最优 cfg（按 SSIM 排名）
echo "========== 阶段 1 排序 (SSIM desc) =========="
sort -t',' -k3 -nr "$RESULTS" | grep cfg | head -5

BEST_CFG=$(sort -t',' -k3 -nr "$RESULTS" | grep cfg | head -1 | cut -d'_' -f1 | sed 's/cfg//')
echo "BEST_CFG=$BEST_CFG"

# ===== 阶段 2: steps 精细 =====
echo "========== 阶段 2: steps 精细 (cfg=$BEST_CFG) ==========" | tee -a "$RESULTS"
for steps in 20 30 50; do
  tag="cfg${BEST_CFG}_s${steps}"
  run_combo "$tag" "tune_${tag}" --cfg_scale "$BEST_CFG" --steps "$steps"
done

# 找出最优 steps
echo "========== 阶段 2 排序 (SSIM desc) =========="
sort -t',' -k3 -nr "$RESULTS" | grep "cfg${BEST_CFG}_s" | head -5

BEST_STEPS=$(sort -t',' -k3 -nr "$RESULTS" | grep "cfg${BEST_CFG}_s" | head -1 | cut -d'_' -f2 | sed 's/s//')
echo "BEST combo: cfg=$BEST_CFG steps=$BEST_STEPS"

# ===== 阶段 3: seed 稳定性 =====
echo "========== 阶段 3: seed 稳定性 (cfg=$BEST_CFG steps=$BEST_STEPS) ==========" | tee -a "$RESULTS"
for seed in 42 231 777; do
  tag="cfg${BEST_CFG}_s${BEST_STEPS}_seed${seed}"
  run_combo "$tag" "tune_${tag}" --cfg_scale "$BEST_CFG" --steps "$BEST_STEPS" --seed "$seed"
done

echo "========== 阶段 3 排序 (SSIM desc) =========="
sort -t',' -k3 -nr "$RESULTS" | grep seed | head -5

# ===== 汇总 =====
echo "========== 全部结果 =========="
sort -t',' -k3 -nr "$RESULTS" | grep -v "^=" | head -20

cat > "$SUMMARY" <<EOF
# DiffBIR v2.1 自动调参汇总
# 时间: $(date)
#
# 全部结果 (按 SSIM 降序):
$(sort -t',' -k3 -nr "$RESULTS" | grep -v "^=" | sed 's/^/  /')
#
# 最优组合:
#   --cfg_scale $BEST_CFG --steps $BEST_STEPS
EOF

echo "调参完成，结果: $RESULTS  / $SUMMARY"
echo "最优: --cfg_scale $BEST_CFG --steps $BEST_STEPS"
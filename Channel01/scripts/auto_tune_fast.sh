#!/usr/bin/env bash
# 快速 DiffBIR v2.1 调参 v2 (修复: GPU 清理 + 容错 + 退出码检查)
# 预计 ~3.5h: Phase1(steps=20) ×3 → Phase2(winner@steps=50)
set -uo pipefail

PROJ="/home/legion/CSIG-VII/Channel01"
PY="/home/legion/anaconda3/envs/diffbir/bin/python"
cd "$PROJ"
LOG="/tmp/auto_tune_fast.log"
SUMMARY="$PROJ/tune_summary.txt"
> "$LOG"  # fresh log

say() { echo "$(date +%H:%M:%S) | $*" | tee -a "$LOG"; }

# 启动前清理：杀死所有 python 子进程，确保 GPU 干净
cleanup_gpu() {
  # 杀掉可能残留的 inference.py / run.py
  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    kill "$pid" 2>/dev/null || true
  done
  sleep 2
  local free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
  say "GPU cleanup done, free=${free_mb} MiB"
  if [ "$free_mb" -lt 4000 ]; then
    say "WARNING: GPU free < 4 GiB, OOM risk!"
  fi
}

run_combo() {
  local tag="$1" outdir="$2"; shift 2
  say ">>> START $tag: $*"
  local t0=$(date +%s)
  # 不再 pipe 到 grep（会丢 stderr/detail），完整记录到 log
  $PY run.py --input_dir data/eval/lq --output_dir "$outdir" "$@" >> "$LOG" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    say "!!! FAIL  $tag: run.py exit=$rc (OOM?)"
    return $rc
  fi
  local csv="${outdir}.csv"
  $PY evaluate.py --pred_dir "$outdir" --gt_dir data/eval/gt --csv "$csv" 2>&1 | \
    grep -E "平均|PSNR|Error" | tee -a "$LOG" || true
  local dt=$(($(date +%s) - t0))
  say "<<< DONE  $tag in ${dt}s"
}

# ===== Init =====
cleanup_gpu

# ===== Phase 1: cfg 网格 @ steps=20 =====
say "===== Phase 1: cfg grid @ steps=20 ====="
PHASE1_OK=()
for cfg in 1.0 2.0 3.0; do
  if run_combo "cfg${cfg}_s20" "tune_cfg${cfg}_s20" --cfg_scale "$cfg" --steps 20; then
    PHASE1_OK+=("cfg${cfg}_s20")
  fi
done

# 汇总 Phase 1
say "===== Phase 1 汇总 ====="
$PY -c "
import csv, os
rows = []
for tag in ['cfg1.0_s20','cfg2.0_s20','cfg3.0_s20']:
    f = f'tune_{tag}.csv'
    if os.path.exists(f):
        r = list(csv.reader(open(f)))[-1]
        rows.append((tag, float(r[1]), float(r[2]), float(r[3])))
if os.path.exists('eval.csv'):
    r = list(csv.reader(open('eval.csv')))[-1]
    rows.append(('cfg4.0_s50_base', float(r[1]), float(r[2]), float(r[3])))
rows.sort(key=lambda x: (-x[2], x[3]))
print('Rank  Tag               PSNR    SSIM    LPIPS')
print('-' * 55)
for i, (tag, psnr, ssim, lpips) in enumerate(rows):
    print(f'{i+1:4d}  {tag:<18} {psnr:6.2f}  {ssim:.4f}  {lpips:.4f}')
if rows:
    print(f'BEST_FAST={rows[0][0]}')
" 2>&1 | tee -a "$LOG"

BEST_FAST=$($PY -c "
import csv, os
rows = []
for tag in ['cfg1.0_s20','cfg2.0_s20','cfg3.0_s20']:
    f = f'tune_{tag}.csv'
    if os.path.exists(f):
        r = list(csv.reader(open(f)))[-1]
        rows.append((tag, float(r[2])))
if os.path.exists('eval.csv'):
    r = list(csv.reader(open('eval.csv')))[-1]
    rows.append(('cfg4.0_s50_base', float(r[2])))
rows.sort(key=lambda x: -x[1])
if rows:
    print(rows[0][0])
")

if [ -z "$BEST_FAST" ]; then
  say "!!! Phase 1 无有效结果，终止"
  exit 1
fi

# ===== Phase 2: 最优 @ steps=50 =====
say "===== Phase 2: Top candidate @ steps=50 ====="
BEST_CFG=$(echo "$BEST_FAST" | grep -oP 'cfg\K[\d.]+' || echo "")
say "Best from Phase 1: $BEST_FAST (cfg=$BEST_CFG)"

if [ "$BEST_FAST" != "cfg4.0_s50_base" ] && [ -n "$BEST_CFG" ]; then
  run_combo "cfg${BEST_CFG}_s50" "tune_cfg${BEST_CFG}_s50" --cfg_scale "$BEST_CFG" --steps 50 || true
fi

# ===== 最终汇总 =====
say "===== 最终排名 ====="
$PY -c "
import csv, os
rows = []
for tagdir in [('cfg1.0_s50','tune_cfg1.0_s50'), ('cfg2.0_s50','tune_cfg2.0_s50'),
               ('cfg3.0_s50','tune_cfg3.0_s50'), ('cfg4.0_s50_base','eval')]:
    tag, d = tagdir
    f = f'{d}.csv'
    if os.path.exists(f):
        r = list(csv.reader(open(f)))[-1]
        rows.append((tag, float(r[1]), float(r[2]), float(r[3])))
rows.sort(key=lambda x: (-x[2], x[3]))
print('FINAL Rank  Tag               PSNR    SSIM    LPIPS')
print('-' * 55)
for i, (tag, psnr, ssim, lpips) in enumerate(rows):
    print(f'{i+1:10d}  {tag:<18} {psnr:6.2f}  {ssim:.4f}  {lpips:.4f}')
" 2>&1 | tee -a "$LOG" | tee "$SUMMARY"

say "===== DONE ====="
echo "结果: $SUMMARY"
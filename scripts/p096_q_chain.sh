#!/usr/bin/env bash
# PROP-096 段 0-b: Q (自前 FPNet、Ahmed の 10,226 bit、J と H を除く) を 1 seed 分 (single → merged) 同じ GPU で順に学習する。
# recipe は F100 と同じ (half −1・80k・bs 256・K 63・uniform decoy) + --drop-j-keys + H の除外 + 40k の ckpt (R13) + last。
# **patience は外す (80k まで必ず回す)**: 1 回目 (2026-10-22) は patience 10 で s7 single が 40k で打ち切られ (val 0.617 で頭打ち、
# lr は cosine の途中 1.6e-4)、40k の ckpt の保存が打ち切りの後ろにあったため保存されず chain が exit 1 で落ちた。F100 は patience 10 でも
# 80k に達していたので recipe の意図は 80k 完走。主に使うのは last (段 0-c) なので、cosine を最後まで下ろす。
# max-minutes は 600 (80k で ~3 h)。80k に達したかは学習後に json の hist の最後の step で assert する。
#   nohup scripts/notify_run.sh p096-q-s7 <log> -- scripts/p096_q_chain.sh <gpu> 7 &
set -euo pipefail
cd "$(dirname "$0")/.."
GPU=$1; SEED=$2
OUT=data/processed/p096/fpnet
mkdir -p "$OUT"
for VIEW in single merged; do
  echo "=== $(date '+%F %T') view=$VIEW seed=$SEED gpu=$GPU"
  CUDA_VISIBLE_DEVICES=$GPU CASMI_MEM_GB=0 CASMI_MAX_WORKERS=6 scripts/run_limited.sh --cores 6 \
    .venv_gpu/bin/python scripts/p008_fpnet.py --half -1 --view "$VIEW" --bits ahmed \
      --exclude-keys data/processed/p096/h_set.parquet --drop-j-keys --patience 1000000 \
      --steps 80000 --max-minutes 600 --save-at 40000 --save-last --seed "$SEED" --tag "_q_s$SEED" --out-dir "$OUT"
  test -s "$OUT/fp_${VIEW}_all_q_s${SEED}_last.pt"
  test -s "$OUT/fp_${VIEW}_all_q_s${SEED}_s40000.pt"
  .venv/bin/python -c "import json,sys; h=json.load(open('$OUT/fp_${VIEW}_all_q_s${SEED}.json'))['hist'][-1]; print('last step', h['step']); sys.exit(0 if h['step']==80000 else 1)"
done
echo "=== $(date '+%F %T') DONE seed=$SEED"

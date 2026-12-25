#!/usr/bin/env bash
# PROP-102 段 4: 提出版の Q (自前 FPNet、Ahmed の 10,226 bit) を全 train で 1 seed 分 (single → merged) 同じ GPU で順に学習する。
# recipe は p096_q_chain.sh (測る版 Q) と同じ (half −1・80k・bs 256・K 63・uniform decoy・patience なし・40k ckpt + last) で、
# 違いは --exclude-keys h_set と --drop-j-keys を外し --include-j (fold J の行と J 構造の decoy も使う) にしたことだけ。
#   CASMI_OWNER=PROP-102 nohup scripts/notify_run.sh p102-qfull-s7 <log> -- scripts/p102_s4_qfull_chain.sh <gpu> 7 &
set -euo pipefail
cd "$(dirname "$0")/.."
GPU=$1; SEED=$2
OUT=data/processed/p102/qfull
mkdir -p "$OUT"
for VIEW in single merged; do
  echo "=== $(date '+%F %T') view=$VIEW seed=$SEED gpu=$GPU"
  CUDA_VISIBLE_DEVICES=$GPU CASMI_MEM_GB=0 CASMI_MAX_WORKERS=6 scripts/run_limited.sh --cores 6 \
    .venv_gpu/bin/python scripts/p008_fpnet.py --half -1 --view "$VIEW" --bits ahmed --include-j --patience 1000000 \
      --steps 80000 --max-minutes 600 --save-at 40000 --save-last --seed "$SEED" --tag "_qfull_s$SEED" --out-dir "$OUT"
  test -s "$OUT/fp_${VIEW}_all_qfull_s${SEED}_last.pt"
  .venv/bin/python -c "import json,sys; h=json.load(open('$OUT/fp_${VIEW}_all_qfull_s${SEED}.json'))['hist'][-1]; print('last step', h['step']); sys.exit(0 if h['step']==80000 else 1)"
done
echo "=== $(date '+%F %T') DONE seed=$SEED"

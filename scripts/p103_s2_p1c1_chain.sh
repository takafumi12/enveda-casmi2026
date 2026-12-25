#!/usr/bin/env bash
# PROP-103 段 2 腕 P1 の jnp_c1 → 採点 (記述):
#   (1) jnp_c1: NB casmi26-p103p1 (scripts/p103_s2_c1nb.py) を資産の木 assets_v1 で、cell 17 は P1 の capture を inject (GPU 1 枚 ~2 h)
#   (2) 採点 scripts/p103_s2_p1_score.py (再生 replay_p1 と c1、床は O6 の c1/o6floor) → experiments/evidence/p103-s2/p1_score.json
# 済んだ段は飛ばす。
#   python3 scripts/attention.py claim p103-s2-p1c1 --owner PROP-103
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s2-p1c1 data/processed/p103/logs/s2_p1c1.log -- scripts/p103_s2_p1c1_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103
S2=$D/s2
L=$D/logs
COMP=data/processed/p093/diag/jnp_c1/comp
H17='# all molecules -> base lists'
NB=$S2/nb/casmi26-p103p1/casmi26-p103p1.ipynb
TREE=$S2/assets_v1/casmi26-p071-assets
test -s $NB && test -d $TREE && test -s $S2/p1/c1/p1_capture.pkl
test -s $D/c1/o6floor/kroot/kaggle/working/submission.csv
for p in e180_400 mb116; do test -s $S2/replay_p1/replay/$p/p103_variants.parquet; done
pick() { for k in $(seq 1 240); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
W=$S2/c1/p1
if [ -s $W/kroot/kaggle/working/submission.csv ]; then
  echo "c1 p1 済み"
else
  G=$(pick)
  echo "=== $(date '+%F %T') c1 p1 (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p096_nbrun.py \
    --nb $NB --comp $COMP --work $W \
    --input casmi26-p096-q=data/processed/kaggle_assets/casmi26-p096-q --input casmi26-p071-assets=$TREE \
    --inject "$H17=$S2/p1/c1/p1_capture.pkl" \
    --soft '# [PROP-026 追加] 段の健全性' --soft-from data/processed/p102/c1/own3d_fix_q/run.json > $L/s2_p1c1_nb.log 2>&1 || { tail -n 30 $L/s2_p1c1_nb.log; exit 1; }
  grep -h "HEALTH_OK\|HEALTH_FAIL\|BIO_OK\|BIO_FAIL\|PCL_OK\|PCL_FAIL" $W/run.log | cut -c1-200 || true
  test -s $W/kroot/kaggle/working/submission.csv
  echo "=== $(date '+%F %T') c1 p1 DONE"
fi
echo "=== $(date '+%F %T') score"
CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s2_p1_score.py > $L/s2_p1_score.log 2>&1 || { tail -n 30 $L/s2_p1_score.log; exit 1; }
grep -E '^(p1|floor_c1) |^\[p103 s2 p1\]' $L/s2_p1_score.log | cut -c1-900
echo "=== $(date '+%F %T') p103-s2-p1c1 DONE"

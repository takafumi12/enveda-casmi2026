#!/usr/bin/env bash
# PROP-102 段 0 (縮めた腕): jnp_c1 を最終の水準で。NB = 本線 p097 v2 の枠の z を z_Q・τ′_Q にした版 (scripts/p102_make_nb.py)、
# cell 17 (engine 1) は PROP-100 の own-D の list の capture (data/processed/p100/c1/own_d_capture.pkl) を inject。
# 基準は PROP-100 の腕 base (data/processed/p100/c1/base = 自前 runner の base の list + 本線の枠 AB)。
#   CASMI_OWNER=PROP-102 nohup scripts/notify_run.sh p102-c1 data/processed/p102/logs/c1_own_d_q.log -- scripts/p102_c1_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
COMP=data/processed/p093/diag/jnp_c1/comp
W=data/processed/p102/c1
H17='# all molecules -> base lists'
NB=data/processed/p102/nb/casmi26-p102q/casmi26-p102q.ipynb
PK=data/processed/p100/c1/own_d_capture.pkl
test -s $NB && test -s $PK
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
G=$(pick)
echo "=== $(date '+%F %T') c1 own_d_q (GPU $G)"
CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p096_nbrun.py \
  --nb $NB --comp $COMP --work $W/own_d_q \
  --input casmi26-p096-q=data/processed/kaggle_assets/casmi26-p096-q --inject "$H17=$PK" \
  --soft '# [PROP-026 追加] 段の健全性' --soft-from data/processed/p100/c1/own_d/run.json
grep -h "HEALTH_OK\|HEALTH_FAIL" $W/own_d_q/run.log | cut -c1-200
echo "=== $(date '+%F %T') DONE"

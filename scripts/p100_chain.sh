#!/usr/bin/env bash
# PROP-100 gate 0 の後段 (行ができてから): ラベル・学習 → engine 1 の list と L1 → 全段の再生 (cands → gpu → replay → 採点) → jnp_c1 (capture → nbrun ×2 → 採点)
#   nohup scripts/notify_run.sh p100-chain data/processed/p100/logs/chain.log -- scripts/p100_chain.sh &
# 行の成果物 (rows/{own,ahmed}/rows/c*of24.pkl が 24 本ずつ) を待ってから始める。各段は成果物で完了を確かめる (非空チェックで成功にしない)
set -euo pipefail
cd "$(dirname "$0")/.."
D=data/processed/p100
for fp in own ahmed; do
  until [ "$(ls $D/rows/$fp/rows/c*of24.pkl 2>/dev/null | wc -l)" -ge 24 ]; do
    pgrep -f "p100_launch.sh" >/dev/null || { [ "$(ls $D/rows/$fp/rows/c*of24.pkl 2>/dev/null | wc -l)" -ge 24 ] || { echo "CHAIN_FAILED: rows $fp が 24 本そろわないまま launcher が終わった"; exit 1; }; }
    sleep 60
  done
done
echo "=== $(date '+%F %T') rows ok"
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p100_train.py
for a in own_d own_nod repro own_d_q25 own_d_q50 own_d_c12; do test -s $D/rankers/$a.pkl || { echo "CHAIN_FAILED: ranker $a"; exit 1; }; done
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p100_score.py
echo "=== $(date '+%F %T') e1 ok"
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
for arm in own_d own_nod repro; do
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p100_replay.py --stage cands --arm $arm
  G=$(pick)
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p100_replay.py --stage gpu --arm $arm
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p100_replay.py --stage replay --arm $arm
done
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p100_replay_score.py --arms own_d,own_nod,repro
echo "=== $(date '+%F %T') replay ok"
CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p100_jnp.py --stage capture --arms own_d,own_nod,repro
H17='# all molecules -> base lists'
for arm in own_d own_nod repro; do
  G=$(pick)
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p096_nbrun.py \
    --nb data/processed/kaggle_push/casmi26-p097-src/casmi26-p097.ipynb --comp data/processed/p093/diag/jnp_c1/comp --work $D/c1/$arm \
    --inject "$H17=$D/c1/${arm}_capture.pkl" --soft '# [PROP-026 追加] 段の健全性' --soft-from data/processed/p096/c1/none/run.json \
    > $D/logs/nbrun_$arm.log 2>&1 &
  sleep 120
done
wait
for arm in own_d own_nod repro; do
  test -s $D/c1/$arm/kroot/kaggle/working/submission.csv || { echo "CHAIN_FAILED: jnp_c1 $arm の submission が無い"; exit 1; }
done
scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p100_jnp.py --stage score --arms own_d,own_nod,repro
echo "=== $(date '+%F %T') CHAIN DONE"

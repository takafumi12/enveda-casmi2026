#!/usr/bin/env bash
# PROP-100 後段の並列版 (p100_chain.sh の own_d の再生まで済んだ後、2026-10-23 17:05 に直列の chain を止めて切り替え):
#   replay <arm...> : 全段の再生 (cands → gpu → replay) を腕ごとに直列で、最後に採点 (own_d を含む全腕)
#   jnp <arm...>    : jnp_c1 の capture → nbrun を腕ごとに並列 → 採点
#   nohup scripts/notify_run.sh p100-<x> data/processed/p100/logs/<x>.log -- scripts/p100_chain2.sh replay own_nod repro &
set -euo pipefail
cd "$(dirname "$0")/.."
D=data/processed/p100
MODE=$1; shift
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
if [ "$MODE" = replay ]; then
  for arm in "$@"; do
    CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p100_replay.py --stage cands --arm $arm
    G=$(pick)
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p100_replay.py --stage gpu --arm $arm
    CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p100_replay.py --stage replay --arm $arm
    for p in e180_400 mb116; do test -s $D/replay/$arm/replay/$p/p100_variants.parquet || { echo "CHAIN_FAILED: replay $arm $p"; exit 1; }; done
  done
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p100_replay_score.py --arms own_d,"$(IFS=,; echo "$*")"
  echo "=== $(date '+%F %T') REPLAY DONE"
elif [ "$MODE" = jnp ]; then
  ARMS=$(IFS=,; echo "$*")
  CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p100_jnp.py --stage capture --arms $ARMS
  H17='# all molecules -> base lists'
  for arm in "$@"; do
    G=$(pick)
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p096_nbrun.py \
      --nb data/processed/kaggle_push/casmi26-p097-src/casmi26-p097.ipynb --comp data/processed/p093/diag/jnp_c1/comp --work $D/c1/$arm \
      --inject "$H17=$D/c1/${arm}_capture.pkl" --soft '# [PROP-026 追加] 段の健全性' --soft-from data/processed/p096/c1/none/run.json \
      > $D/logs/nbrun_$arm.log 2>&1 &
    sleep 120
  done
  wait
  for arm in "$@"; do
    test -s $D/c1/$arm/kroot/kaggle/working/submission.csv || { echo "CHAIN_FAILED: jnp_c1 $arm の submission が無い"; exit 1; }
  done
  scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p100_jnp.py --stage score --arms $ARMS
  echo "=== $(date '+%F %T') JNP DONE"
fi

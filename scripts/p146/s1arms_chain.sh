#!/usr/bin/env bash
# PROP-146 段 1-1: p146-rule の後に NPX5_r{1,2}_f{0..4} と NPUX5_r{1,2}_f{0..4} (20 本) を 8 seed (OOF つき、θ 用) で学ぶ。採点は別の stage
# usage: CASMI_OWNER=PROP-146 nohup scripts/notify_run.sh p146-s1arms <log> -- scripts/run_limited.sh --cores 16 bash scripts/p146/s1arms_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."
export CASMI_MAX_WORKERS=16 PYTHONPATH=$PWD/src PYTHONHASHSEED=0
unset CASMI_P146_PRE_RULE
test -f data/processed/p146/fit/R/pool_rows.parquet
for r in r1 r2; do
  for f in 0 1 2 3 4; do
    for a in NPX5 NPUX5; do
      n=${a}_${r}_f${f}
      if [ -f experiments/evidence/p146-s1/fit/R/arms/$n.json ]; then echo "== skip $n (済み)"; continue; fi
      echo "== arm $n $(date)"
      .venv/bin/python scripts/p146/fit_k.py --stage arm --arm $n --nseed 8
    done
  done
done
echo "P146_S1ARMS_DONE $(date)"

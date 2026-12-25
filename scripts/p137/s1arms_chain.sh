#!/usr/bin/env bash
# PROP-137 段 1 の主の腕 NPX の残りの割り (r2〜r4・r6) × 学習側の半分 h0・h1 を 8 seed (OOF つき、θ 用) で学ぶ。採点はしない
# (判定は p137-rule-s を登録してから別の stage で)。r1 の 2 本は K-agg で 16 seed 済み (先頭 8 本を使う)
# usage: CASMI_OWNER=PROP-137 nohup scripts/notify_run.sh p137-s1arms <log> -- scripts/run_limited.sh --cores 16 bash scripts/p137/s1arms_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."
export CASMI_MAX_WORKERS=16 PYTHONPATH=$PWD/src
test -f data/processed/p137/fit/np_rows.parquet
for r in r2 r3 r4 r6; do
  for h in 0 1; do
    a=NPX_${r}_h${h}
    if [ -f experiments/evidence/p137-s0/arms/$a.json ]; then echo "== skip $a (済み)"; continue; fi
    echo "== arm $a $(date)"
    .venv/bin/python scripts/p137/fit_x.py --stage arm --arm $a --nseed 8
  done
done
echo "S1ARMS_CHAIN_DONE $(date)"

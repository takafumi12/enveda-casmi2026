#!/usr/bin/env bash
# PROP-137 段 0 K-floor: A′ と同じ設定の腕を H の問いの塊の無作為な半分 (割り k = 0..4、fit_x.floor_half) で 2 本ずつ、8 seed・OOF なし。
# 採点は fit_x --stage floor (θ は A′ の 2.0115 に固定と守りなし)。済んだ腕は飛ばす
# usage: CASMI_OWNER=PROP-137 nohup scripts/notify_run.sh p137-floor <log> -- scripts/run_limited.sh --cores 16 bash scripts/p137/floor_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."
export CASMI_MAX_WORKERS=16 PYTHONPATH=$PWD/src
for k in 0 1 2 3 4; do
  for s in a b; do
    a=FLOOR_${k}_${s}
    if [ -f experiments/evidence/p137-s0/arms/$a.json ]; then echo "== skip $a (済み)"; continue; fi
    echo "== arm $a $(date)"
    .venv/bin/python scripts/p137/fit_x.py --stage arm --arm $a --nseed 8 --no-oof
  done
done
.venv/bin/python scripts/p137/fit_x.py --stage floor
echo "FLOOR_CHAIN_DONE $(date)"

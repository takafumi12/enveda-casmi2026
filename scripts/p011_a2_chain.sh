#!/usr/bin/env bash
# PROP-011 §3: A'' (FPNet 床、p008-floor) の上で B12'' − A'' の符号を確かめる。p008-floor chain の完了 (DONE 行) を待つ。
#   nohup scripts/notify_run.sh p011-a2 <log> -- bash scripts/p011_a2_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p008/logs/floor_chain.log
until grep -q "DONE p008-floor" $L; do
  if grep -q "Traceback\|学習が落ちた" $L; then echo "p008-floor が落ちた"; exit 1; fi
  if ! pgrep -f "p008_floor_chain.sh" > /dev/null && ! grep -q "DONE p008-floor" $L; then echo "p008-floor chain が DONE を書かずに消えた"; exit 1; fi
  sleep 60
done
for e in t0 t101 t102; do for s in 0 1 2 3 4; do test -s data/processed/p008/own_b_cands/$e/cands_s$s.parquet; done; done
FEAT_PREFIX=own_b ARMS=B12 bash scripts/p011_chain.sh
CASMI_CPU_FIRST=40 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p011_judge.py \
  --arm B12_own_b:data/processed/p011/B12_own_b_cands --base data/processed/p008/own_b_cands --feat-prefix own_b \
  --out experiments/evidence/p011-b12-a2/
echo "DONE p011-a2"

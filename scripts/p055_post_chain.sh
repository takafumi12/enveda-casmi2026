#!/usr/bin/env bash
# PROP-055: 表づくり (p055_r1_chain.sh) の完了を待ってから R1 の学習 → 判定 (S と R、J はこの 1 回)。
#   nohup scripts/notify_run.sh p055-judge <log> -- bash scripts/p055_post_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p055/logs/r1data3.log
until grep -q "DONE p055-r1data" $L; do
  if grep -qE "Traceback|AssertionError|FAILED|Error" $L; then echo "表づくりが失敗した"; exit 1; fi
  sleep 60
done
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p055_r1.py
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p055_score.py
echo "DONE p055-judge"

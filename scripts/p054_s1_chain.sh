#!/usr/bin/env bash
# PROP-054 段 1: 再生 (3 panel、.venv_fwd) → 採点と線 (.venv)。mf・pop (p054_mf.py) と R0-b の parity は先に済ませておく。
# nohup scripts/notify_run.sh p054-s1 data/processed/p054/logs/s1.log -- bash scripts/p054_s1_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
for p in mb116 e180_400 e180_rest1172; do
  test -s data/processed/p054/mf/${p}.parquet || { echo "mf が無い: $p"; exit 3; }
done
test -s experiments/evidence/p054-g0/parity_mf.json || { echo "R0-b の parity が無い"; exit 3; }
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p054_replay.py mb116 e180_400 e180_rest1172
for p in mb116 e180_400 e180_rest1172; do
  test -s data/processed/p054/replay/${p}/p054_variants.parquet || { echo "再生の出力が無い: $p"; exit 4; }
done
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p054_score.py
test -s experiments/evidence/p054-g0/g0.json || { echo "g0.json が無い"; exit 5; }
echo "p054 s1 chain done"

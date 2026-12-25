#!/usr/bin/env bash
# PROP-103 段 2 gate 0-b の全行 + pool_v1 の表: train → trainkey (rdkit 2026.3.3) → pool v2 → check v2 → compare (g0b_full.json) → pool v1。
# 済んだ段は成果物で飛ばす。10-25: 1 回目は train の key を 2025.3.6 で作り I2 が割れた → trainkey 段を足した。
# usage: CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s2-tables data/processed/p103/logs/s2_tables.log -- bash scripts/p103_s2_tables_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=data/processed/p103/s2
EV=experiments/evidence/p103-s2
PY=.venv_fwd/bin/python
export CASMI_MAX_WORKERS=${CASMI_MAX_WORKERS:-16}
run() { scripts/run_limited.sh --cores 16 $PY scripts/p103_s2_tables.py "$@"; }
echo "=== p103-s2-tables START $(date)"
[ -f $D/tables_train/res/analog_struct/train_coresmi_off.npy ] || run train
[ -f $D/tables_train/pool/key_r26.json ] || scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p103_s2_tables.py trainkey
[ -f $D/tables_v2/res/fragnet/rec_boff.npy ] || run pool --which v2
[ -f $EV/tables_v2.json ] || run check --which v2
run compare
[ -f $D/tables_v1/res/fragnet/rec_boff.npy ] || run pool --which v1
[ -f $EV/tables_v1.json ] || run check --which v1
echo "=== p103-s2-tables DONE $(date)"

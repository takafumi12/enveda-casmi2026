#!/usr/bin/env bash
# PROP-102 段 1: 段 2 の dcol の 3 腕の行に fragnet 14 列 (jh の表) を差す → data/processed/p102/rows_fn/jh_<腕>/
#   CASMI_OWNER=PROP-102 nohup scripts/notify_run.sh p102-s1-fndcol data/processed/p102/s1/logs/fndcol.log -- scripts/p102_s1_rows_fn_dcol.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
for arm in own3d own3d_fix feD_fix; do
  scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p102_s1_rows_fn.py --tables jh --src dcol:$arm
  test -s data/processed/p102/rows_fn/rows_fn_log_$arm.json || { echo "CHAIN_FAILED: $arm"; exit 1; }
done
echo ALL DONE

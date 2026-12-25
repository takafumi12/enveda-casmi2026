#!/usr/bin/env bash
# c1104-E1STACK の R 版の gate 0: 腕 nan と rank61 を学び (10 本 × 4 seed)、採点まで (CPU 8)
#   CASMI_OWNER=CHK1113 nohup scripts/notify_run.sh chk1113-e1stack <log> -- bash scripts/chk1113/e1stack_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."
export P136XR_VAR=R PYTHONHASHSEED=0 PYTHONPATH=src CASMI_MAX_WORKERS=8
for V in nan rank61; do
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/chk1113/e1stack_r_g0.py --stage arms --var $V
done
scripts/run_limited.sh --cores 8 .venv/bin/python scripts/chk1113/e1stack_r_g0.py --stage score

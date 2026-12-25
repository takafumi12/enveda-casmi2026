#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONHASHSEED=0 PYTHONPATH=$PWD/src CASMI_MAX_WORKERS=8
for s in ev1 dw guards; do
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p147/bshape.py --stage $s || { echo "$(date '+%F %T') CHAIN_FAILED: bshape $s"; exit 1; }
done
echo "$(date '+%F %T') p147-bshape-ev1 DONE"

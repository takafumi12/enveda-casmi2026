#!/usr/bin/env bash
# PROP-145 gate 0 (p145-g0): G3 の窓 → stack の seed 7 の学び直し → 知名度 1 列の腕 → 採点 (CPU 8)
#   CASMI_OWNER=PROP-145 nohup scripts/notify_run.sh p145-g0 <log> -- bash scripts/p145/g0_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."
export P136XR_VAR=R PYTHONHASHSEED=0 PYTHONPATH=src CASMI_MAX_WORKERS=8
for S in win refit pop score; do
  scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p145/g0.py --stage $S
done

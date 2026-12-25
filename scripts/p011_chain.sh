#!/usr/bin/env bash
# PROP-011 ①②: 2×2 の学習 (B12 → B2 → B1) → eval_panels (base = A')。A'' 上の B12'' は FEAT_PREFIX=own_b で別に回す。
#   nohup scripts/notify_run.sh p011-rank <log> -- bash scripts/p011_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
export CASMI_CPU_FIRST=${CASMI_CPU_FIRST:-40}  # PROP-010 (8-23)・FPNet 床 (20-25) と重ねない
P=${FEAT_PREFIX:-own}; ARMS=${ARMS:-"B12 B2 B1"}
for arm in $ARMS; do
  CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p011_rank.py --arm $arm \
    --feat-prefix $P --out data/processed/p011
done
echo "DONE p011-chain $P"

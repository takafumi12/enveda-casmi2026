#!/usr/bin/env bash
# PROP-147 段 0 A_0 (器の identity): B の器で hx 0 行の腕 10 本 (8 seed、16 スレッド = 保存の NPX@R と同じ) → 保存の A と全桁一致
#   evidence experiments/evidence/p147-s0/a0_ident.json。完了 = log の最後が "p147-a0 DONE"
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONHASHSEED=0 PYTHONPATH=$PWD/src CASMI_MAX_WORKERS=16
L=data/processed/p147/logs/a0; mkdir -p $L
for r in r1 r2 r3 r4 r6; do for h in h0 h1; do echo A0_${r}_${h}; done; done | \
  xargs -P 2 -I{} bash -c 'scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/fit_b.py --stage arm --arm {} > '$L'/{}.log 2>&1 || { echo "CHAIN_FAILED arm {}"; exit 255; }'
scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p147/fit_b.py --stage ident > $L/ident.log 2>&1 || { echo "$(date '+%F %T') CHAIN_FAILED: A_0 ($L/ident.log)"; exit 1; }
echo "$(date '+%F %T') p147-a0 DONE"

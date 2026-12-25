#!/usr/bin/env bash
# PROP-102 段 1 (表) の chain: fragnet full → jh → derivation (full・jh を 1 回で) → 行の fragnet 列の差し替え → 照合
#   CASMI_OWNER=PROP-102 nohup scripts/notify_run.sh p102-s1-chain data/processed/p102/s1/logs/chain.log -- scripts/p102_s1_chain.sh &
# 各段は成果物で完了を確かめる
set -euo pipefail
cd "$(dirname "$0")/.."
T=data/processed/p102/tables
for v in full jh; do
  scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p102_s1_fragnet.py --ver $v --step reccheck,sets,countA,featB,fitB
  test -s $T/$v/res/fragnet/stageB.txt || { echo "CHAIN_FAILED: fragnet $v"; exit 1; }
done
echo "=== $(date '+%F %T') fragnet ok"
scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p102_s1_derivation.py
for v in full jh; do test -s $T/$v/res/derivation/prior_tables.pkl || { echo "CHAIN_FAILED: derivation $v"; exit 1; }; done
echo "=== $(date '+%F %T') derivation ok"
scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p102_s1_rows_fn.py --tables jh,full
test -s data/processed/p102/rows_fn/rows_fn_log.json || { echo "CHAIN_FAILED: rows_fn"; exit 1; }
echo "=== $(date '+%F %T') rows_fn ok"
scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p102_s1_compare.py
test -s experiments/evidence/p102-s1/compare.json || { echo "CHAIN_FAILED: compare"; exit 1; }
echo "=== $(date '+%F %T') ALL DONE"

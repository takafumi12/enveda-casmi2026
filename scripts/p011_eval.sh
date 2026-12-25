#!/usr/bin/env bash
# PROP-011: arm の候補表を eval_panels (base = A' own_cands、抽出 3 × seed 5) で採点し層別も保存する。
#   bash scripts/p011_eval.sh <arm 名 (B12 等)> <ledger id> [CASMI_CPU_FIRST]
set -euo pipefail
cd "$(dirname "$0")/.."
A=$1; ID=$2; export CASMI_CPU_FIRST=${3:-40}
ARGS=""
for t in t0 t101 t102; do for s in 0 1 2 3 4; do
  ARGS="$ARGS --arm $t:$s:data/processed/p011/${A}_cands/$t/cands_s$s.parquet --base $t:$s:data/processed/p008/own_cands/$t/cands_s$s.parquet"
done; done
E=experiments/evidence/p011-$(echo $A | tr A-Z_ a-z-)
mkdir -p $E
scripts/run_limited.sh --cores 8 .venv/bin/python scripts/eval_panels.py $ARGS --out $E/ --strata-id $ID
echo "DONE p011-eval $A"

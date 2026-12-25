#!/usr/bin/env bash
# PROP-137 段 0 K-agg: A′ (作り直し)・NPX_r1 の 2 本を 16 seed (OOF は先頭 8) で学び → kagg (identity・θ・まとめた C・τ)。prep は済みの前提
# usage: CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 bash scripts/p137/kagg_chain.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export CASMI_MAX_WORKERS=16 PYTHONPATH=$PWD/src
test -f data/processed/p137/fit/np_rows.parquet
for a in A_prime NPX_r1_h0 NPX_r1_h1; do
  if [ -f experiments/evidence/p137-s0/arms/$a.json ]; then echo "== skip $a (済み)"; continue; fi
  echo "== arm $a $(date)"
  .venv/bin/python scripts/p137/fit_x.py --stage arm --arm $a --nseed 16
done
echo "== kagg $(date)"
.venv/bin/python scripts/p137/fit_x.py --stage kagg
echo "KAGG_CHAIN_DONE $(date)"

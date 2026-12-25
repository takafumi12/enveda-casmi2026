#!/usr/bin/env bash
# PROP-071 設計レビュー B2 (b): engine 2 を BIO old / new で J-np・J-c1 に回す (GPU 1 = new、GPU 2 = old) → 比較
#   nohup scripts/notify_run.sh p071-j data/processed/p071/logs/j_chain.log -- bash scripts/p071_j_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
lane() {
  local bio=$1 gpu=$2 first=$3
  for p in jnp jc1; do
    [ -f data/processed/p071/e2/$bio/$p/eng_lists.json ] && continue
    CUDA_VISIBLE_DEVICES=$gpu CASMI_MEM_GB=0 CASMI_CPU_FIRST=$first NUMBA_NUM_THREADS=12 \
      scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p071_e2.py --bio $bio \
      --comp data/processed/p071/panels/$p --work data/processed/p071/e2/$bio/$p > data/processed/p071/logs/e2_${bio}_$p.log 2>&1
  done
}
lane new 1 40 & A=$!
lane old 2 52 & B=$!
wait $A; wait $B
CASMI_CPU_FIRST=40 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p071_e2cmp.py
echo "J DONE"

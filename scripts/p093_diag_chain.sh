#!/usr/bin/env bash
# PROP-093 §7 の切り分け: 1 つの comp で engine 2 を base → live。 usage: scripts/p093_diag_chain.sh <name>
set -euo pipefail
cd "$(dirname "$0")/.."
MODES=${MODES:-"base live"}
for mode in $MODES; do
  gpu=""
  for i in $(seq 1 120); do gpu=$(scripts/gpu_pick.sh 2>/dev/null || true); [ -n "$gpu" ] && break; sleep 60; done
  [ -n "$gpu" ] || { echo "GPU が空かない"; exit 1; }
  echo "=== $(date +%H:%M) $1 $mode (GPU $gpu)"
  if [ "$mode" = live ] && [ ! -f data/processed/p093/diag/$1/assets/ref_emb.npz ]; then
    mkdir -p data/processed/p093/diag/$1/assets
    CUDA_VISIBLE_DEVICES=$gpu CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p093_embed_refs.py \
      --train data/processed/p093/diag/$1/comp/train.parquet --out data/processed/p093/diag/$1/assets/ref_emb.npz
  fi
  CUDA_VISIBLE_DEVICES=$gpu CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p093_diag.py --stage e2 --name "$1" --mode $mode
done
echo "=== diag $1 DONE"

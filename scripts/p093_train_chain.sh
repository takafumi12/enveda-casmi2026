#!/usr/bin/env bash
# PROP-093: 本物の埋め込みで学習の組 → mixer (資産 data/processed/p093/assets) を続けて作る。
#   nohup scripts/notify_run.sh p093-train data/processed/p093/logs/train.log -- scripts/p093_train_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""
echo "=== $(date +%H:%M) pairs (real)"
NUMBA_NUM_THREADS=16 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p093_pairs.py --membership real --emb real
echo "=== $(date +%H:%M) mixer (real)"
scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p093_mixer.py --pairs real_real --emb real
echo "=== train chain DONE $(date +%H:%M)"

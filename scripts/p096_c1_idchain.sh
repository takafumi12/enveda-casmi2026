#!/usr/bin/env bash
# PROP-096 段 2 (c) の基盤の identity: 腕 none_inj (p097、cell 17 を inject) → none と比べる。
#   nohup scripts/notify_run.sh p096-c1-id data/processed/p096/logs/c1_id.log -- scripts/p096_c1_idchain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/p096_c1_chain.sh none_inj
scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p096_c1_identity.py

#!/usr/bin/env bash
# PROP-103 段 2 I10 の 2 回目の pass: v2 (元と照合) → v1 (P1・P2 用)。骨格の cache は v2・v1 で共有。済んだ段は成果物で飛ばす。
# usage: CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s2-pop2 data/processed/p103/logs/s2_pop2.log -- bash scripts/p103_s2_pop2_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=data/processed/p103/s2/pop2
EV=experiments/evidence/p103-s2
export CASMI_MAX_WORKERS=${CASMI_MAX_WORKERS:-24}
run() { scripts/run_limited.sh --cores 24 .venv/bin/python scripts/p103_s2_pop2.py "$@"; }
echo "=== p103-s2-pop2 START $(date)"
for w in v2 v1; do
  [ -f $D/skel_$w.npz ] || run --which $w --stage skel
  [ -f $EV/pop2_$w.json ] || run --which $w --stage apply
done
echo "=== p103-s2-pop2 DONE $(date)"

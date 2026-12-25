#!/usr/bin/env bash
# PROP-099 縮めた判定 (i) の枠の作り直し (3 panel)。nohup scripts/notify_run.sh p099-frame data/processed/p099/logs/frame_chain.log -- scripts/p099_frame_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p099/logs
pick() { for k in $(seq 1 60); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
for p in e180_400 mb116 e180_rest1172; do
  if [ ! -s data/processed/p099/frame/$p.json ]; then
    G=$(pick)
    echo "=== $(date '+%F %T') frame $p (GPU $G)"
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 CASMI_MAX_WORKERS=32 scripts/run_limited.sh --cores 32 .venv_fwd/bin/python scripts/p099_frame.py \
      --panel $p > $L/frame_$p.log 2>&1 || { tail -n 30 $L/frame_$p.log; exit 1; }
    tail -n 1 $L/frame_$p.log | cut -c1-400
  fi
done
echo "=== $(date '+%F %T') DONE"

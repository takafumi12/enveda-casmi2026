#!/usr/bin/env bash
# PROP-134 段 2 K4 (a): 包み scripts/p134/hfeat.py を 4 通り (H 33 問い old・up1、lane:mb32 nb・old) で回し、k4a.py で p128 と比べる (GPU 1 枚、~25 分)
#   CASMI_OWNER=PROP-134 nohup scripts/notify_run.sh p134-k4a data/processed/p134/logs/k4a.log -- bash scripts/p134/k4a_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/../.."
D=$(realpath data)/processed; L=$D/p134/logs; Q=$D/p134/hfeat/k4a_qids.txt
G=$(scripts/gpu_pick.sh)
run() {   # set parts extra...
  local s=$1 p=$2; shift 2
  echo "=== $(date '+%F %T') $s $p GPU $G"
  P128_MODE=set CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p134/hfeat.py \
    --parts $p --set $s --tag k4a "$@" > $L/k4a_${s/:/_}_$p.log 2>&1 || { tail -n 20 $L/k4a_${s/:/_}_$p.log; echo "CHAIN_FAILED: $s $p"; exit 1; }
  tail -n 1 $L/k4a_${s/:/_}_$p.log | cut -c1-300
}
run h old --qids $Q
run lane:mb32 nb
run lane:mb32 old
run h up1 --qids $Q
scripts/run_limited.sh --cores 2 .venv/bin/python scripts/p134/k4a.py
echo "p134-k4a DONE"

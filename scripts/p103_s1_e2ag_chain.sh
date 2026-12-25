#!/usr/bin/env bash
# PROP-103 段 1 O1O2: engine 2 の合意の表を枠の腕 q (base の枠) と o12 (自前の枠) で作り直す (scripts/p103_s1_e2ag.py)。
# 2 腕を並べて回す (各 12 コア、同じ GPU 1 枚)。panel は mb116 → e180_400。済んだ panel は飛ばす。
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s1-e2ag data/processed/p103/logs/e2ag.log -- scripts/p103_s1_e2ag_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103
mkdir -p $D/logs $D/e2ag
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
G=$(pick)
echo "=== $(date '+%F %T') e2ag q・o12 (GPU $G)"
pids=()
for arm in q o12; do
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python \
    scripts/p103_s1_e2ag.py --arm $arm --panel mb116 --panel e180_400 > $D/logs/e2ag_$arm.log 2>&1 &
  pids+=($!)
  sleep 20
done
rc=0
for i in 0 1; do wait ${pids[$i]} || rc=1; done
for arm in q o12; do grep '^\[p103 e2ag\]' $D/logs/e2ag_$arm.log | cut -c1-500 || true; done
if [ $rc -ne 0 ]; then for arm in q o12; do tail -n 20 $D/logs/e2ag_$arm.log; done; exit 1; fi
echo "=== $(date '+%F %T') DONE"

#!/usr/bin/env bash
# PROP-103 段 1 O6: engine 2 の再走 (dump の hook つき、e2ag q と同じ入力、GPU 1 枚) → 腕 base・o6s0・o6s1 の ranker (b) と list (CPU)。
# scripts/p103_s1_e2o6.py。panel は e180_400 → mb116。済んだ panel は飛ばす。
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s1-e2o6 data/processed/p103/logs/e2o6.log -- scripts/p103_s1_e2o6_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103
mkdir -p $D/logs $D/e2o6
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
for p in e180_400 mb116; do
  if [ -s $D/e2o6/rep/e2k25/$p/p103_check.json ]; then echo "run $p 済み"; continue; fi
  G=$(pick)
  echo "=== $(date '+%F %T') e2o6 run $p (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python \
    scripts/p103_s1_e2o6.py --stage run --panel $p > $D/logs/e2o6_run_$p.log 2>&1 || { tail -n 30 $D/logs/e2o6_run_$p.log; exit 1; }
  grep '^\[p103 e2o6 run\]' $D/logs/e2o6_run_$p.log | cut -c1-500
done
echo "=== $(date '+%F %T') e2o6 arms"
CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p103_s1_e2o6.py --stage arms \
  > $D/logs/e2o6_arms.log 2>&1 || { tail -n 30 $D/logs/e2o6_arms.log; exit 1; }
grep '^\[p103 e2o6 arms\]' $D/logs/e2o6_arms.log | cut -c1-500
echo "=== $(date '+%F %T') DONE"

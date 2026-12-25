#!/usr/bin/env bash
# PROP-084 ④: engine 2 (+PCL) を 3 panel に回す (2 本並走: GPU 1 = e180_400 → mb116、GPU 2 = e180_rest1172)。PCL なしは p071/e2/new を使う。
#   nohup scripts/notify_run.sh p084-e2 data/processed/p084/logs/e2_chain.log -- bash scripts/p084_e2_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
lane() {  # lane <gpu> <cpu_first> <panels...>
  local gpu=$1 first=$2; shift 2
  for p in "$@"; do
    [ -f data/processed/p084/e2/pcl/$p/eng_lists.json ] && { echo "skip $p"; continue; }
    rm -rf data/processed/p084/e2/pcl/$p
    CUDA_VISIBLE_DEVICES=$gpu CASMI_MEM_GB=0 CASMI_CPU_FIRST=$first NUMBA_NUM_THREADS=12 \
      scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p084_e2.py \
      --comp data/processed/p033/panels/$p --work data/processed/p084/e2/pcl/$p \
      > data/processed/p084/logs/e2_pcl_$p.log 2>&1
    echo "done $p $(date +%T)"
  done
}
mkdir -p data/processed/p084/logs
lane 1 40 e180_400 mb116 & A=$!
lane 2 52 e180_rest1172 & B=$!
wait $A; ra=$?; wait $B; rb=$?
[ $ra -eq 0 ] && [ $rb -eq 0 ]
for p in mb116 e180_400 e180_rest1172; do test -s data/processed/p084/e2/pcl/$p/eng_lists.json; done
echo "ALL DONE"

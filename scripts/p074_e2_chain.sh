#!/usr/bin/env bash
# PROP-074 gate 0: engine 2 を ranker の 3 設定 (bag / bagalt / basealt) で 3 panel に回す (3 本並走: GPU 1・2・3、各 10 コア = 計 30)。
# 本線 (base) は PROP-071 の data/processed/p071/e2/new/<panel>/eng_lists.json を使う。
#   nohup scripts/notify_run.sh p074-e2 data/processed/p074/logs/e2_chain.log -- bash scripts/p074_e2_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
PANELS="mb116 e180_400 e180_rest1172"
lane() {  # lane <cfg> <gpu> <cpu_first>
  local cfg=$1 gpu=$2 first=$3
  for p in $PANELS; do
    [ -f data/processed/p074/e2/$cfg/$p/eng_lists.json ] && { echo "skip $cfg $p"; continue; }
    rm -rf data/processed/p074/e2/$cfg/$p
    CUDA_VISIBLE_DEVICES=$gpu CASMI_MEM_GB=0 CASMI_CPU_FIRST=$first NUMBA_NUM_THREADS=10 \
      scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p074_e2.py --cfg $cfg \
      --comp data/processed/p033/panels/$p --work data/processed/p074/e2/$cfg/$p \
      > data/processed/p074/logs/e2_${cfg}_$p.log 2>&1
    echo "done $cfg $p $(date +%T)"
  done
}
mkdir -p data/processed/p074/logs
lane bag 1 40 & A=$!   # 2 回目 (10-17 11:10) は bag が済んでいるので skip
lane bagalt 2 50 & B=$!
lane basealt 3 60 & C=$!
ra=0; rb=0; rc=0
wait $A || ra=$?; wait $B || rb=$?; wait $C || rc=$?
[ $ra -eq 0 ] && [ $rb -eq 0 ] && [ $rc -eq 0 ]
for c in bag bagalt basealt; do for p in $PANELS; do test -s data/processed/p074/e2/$c/$p/eng_lists.json; done; done
echo "ALL DONE"

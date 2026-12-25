#!/usr/bin/env bash
# PROP-074 設計レビュー B1: 旧 BIO の土台 (p070 系) で engine 2 を depth 7 (cfg bag) で 3 panel に回す (3 本並走: GPU 1・2・3、各 10 コア)。
# depth 6 の旧 BIO は data/processed/p071/e2/old/<panel>。回した後に ρ を測る (experiments/evidence/p074-gate0/rho.py)
#   nohup scripts/notify_run.sh p074-rho data/processed/p074/logs/rho_chain.log -- bash scripts/p074_rho_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
run1() {  # run1 <panel> <gpu> <cpu_first>
  local p=$1 gpu=$2 first=$3 w=data/processed/p074/e2/bag_oldbio/$1
  [ -f $w/eng_lists.json ] && { echo "skip $p"; return 0; }
  rm -rf $w
  CUDA_VISIBLE_DEVICES=$gpu CASMI_MEM_GB=0 CASMI_CPU_FIRST=$first NUMBA_NUM_THREADS=10 \
    scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p074_e2.py --cfg bag --bio old \
    --comp data/processed/p033/panels/$p --work $w > data/processed/p074/logs/e2_bag_oldbio_$p.log 2>&1
  echo "done $p $(date +%T)"
}
run1 mb116 1 40 & A=$!
run1 e180_400 2 50 & B=$!
run1 e180_rest1172 3 60 & C=$!
ra=0; rb=0; rc=0
wait $A || ra=$?; wait $B || rb=$?; wait $C || rc=$?
[ $ra -eq 0 ] && [ $rb -eq 0 ] && [ $rc -eq 0 ]
CASMI_CPU_FIRST=40 CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python experiments/evidence/p074-gate0/rho.py
echo "RHO DONE"

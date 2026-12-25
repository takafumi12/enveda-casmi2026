#!/usr/bin/env bash
# PROP-071 gate 0: engine 2 を BIO old / new で 3 panel に回す (2 本並走: GPU 1 = new、GPU 2 = old)。
#   nohup scripts/notify_run.sh p071-e2 data/processed/p071/logs/e2_chain.log -- bash scripts/p071_e2_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
PANELS="mb116 e180_400 e180_rest1172"
lane() {  # lane <bio> <gpu> <cpu_first>
  local bio=$1 gpu=$2 first=$3
  for p in $PANELS; do
    [ -f data/processed/p071/e2/$bio/$p/eng_lists.json ] && { echo "skip $bio $p"; continue; }
    rm -rf data/processed/p071/e2/$bio/$p
    CUDA_VISIBLE_DEVICES=$gpu CASMI_MEM_GB=0 CASMI_CPU_FIRST=$first NUMBA_NUM_THREADS=12 \
      scripts/run_limited.sh --cores 12 .venv_fwd/bin/python scripts/p071_e2.py --bio $bio \
      --comp data/processed/p033/panels/$p --work data/processed/p071/e2/$bio/$p \
      > data/processed/p071/logs/e2_${bio}_$p.log 2>&1
    echo "done $bio $p $(date +%T)"
  done
}
mkdir -p data/processed/p071/logs
lane new 1 40 & A=$!
lane old 2 52 & B=$!
wait $A; ra=$?; wait $B; rb=$?
[ $ra -eq 0 ] && [ $rb -eq 0 ]
for b in new old; do for p in $PANELS; do test -s data/processed/p071/e2/$b/$p/eng_lists.json; done; done
echo "ALL DONE"

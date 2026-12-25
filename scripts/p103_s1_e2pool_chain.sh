#!/usr/bin/env bash
# PROP-103 段 1 O3O8: engine 2 を自前の COCONUT bank・BIO・PCL で回し直す (scripts/p103_s1_e2pool.py)。panel は mb116 → e180_400、済んだ panel は飛ばす。
#   python3 scripts/attention.py claim p103-s1-e2pool --owner PROP-103
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s1-e2pool data/processed/p103/logs/e2pool.log -- scripts/p103_s1_e2pool_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103
mkdir -p $D/logs $D/e2pool
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
G=$(pick)
echo "=== $(date '+%F %T') e2pool o38 (GPU $G)"
CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python \
  scripts/p103_s1_e2pool.py --panel mb116 --panel e180_400 > $D/logs/e2pool_o38.log 2>&1 || { tail -n 30 $D/logs/e2pool_o38.log; exit 1; }
grep '^\[p103 e2pool\]' $D/logs/e2pool_o38.log | cut -c1-600
echo "=== $(date '+%F %T') DONE"

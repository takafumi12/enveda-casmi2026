#!/usr/bin/env bash
# PROP-074 提出版 (depth の 2 行だけ、seed の行なし) の engine 2 を手元で回す: 可視 12 分子 (d6 = 本線・d7) = 健全性の陽性対照の期待値、
# MB116・E180 400 (d7) = gate 0 の bag (seed の行あり) と全分子一致の確認。3 本並走 (GPU 1・2・3、各 10 コア)
#   nohup scripts/notify_run.sh p074-d7 data/processed/p074/logs/d7_chain.log -- bash scripts/p074_d7_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
run1() {  # run1 <cfg> <comp> <name> <gpu> <cpu_first>
  local w=data/processed/p074/e2/$1/$3
  [ -f $w/eng_lists.json ] && { echo "skip $1 $3"; return 0; }
  rm -rf $w
  CUDA_VISIBLE_DEVICES=$4 CASMI_MEM_GB=0 CASMI_CPU_FIRST=$5 NUMBA_NUM_THREADS=10 \
    scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p074_e2.py --cfg $1 --comp $2 --work $w \
    > data/processed/p074/logs/e2_${1}_$3.log 2>&1
  echo "done $1 $3 $(date +%T)"
}
(run1 d6 data/processed/p074/visible12 visible12 1 40 && run1 d7 data/processed/p074/visible12 visible12 1 40) & A=$!
run1 d7 data/processed/p033/panels/mb116 mb116 2 50 & B=$!
run1 d7 data/processed/p033/panels/e180_400 e180_400 3 60 & C=$!
ra=0; rb=0; rc=0
wait $A || ra=$?; wait $B || rb=$?; wait $C || rc=$?
[ $ra -eq 0 ] && [ $rb -eq 0 ] && [ $rc -eq 0 ]
echo "D7 DONE"

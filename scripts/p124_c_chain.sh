#!/usr/bin/env bash
# PROP-124 (C) 段 1b の前半: engine 2 の X の dump (GPU、5 lane) と GBM の学び直し (CPU、腕 base・f0〜f4) を並行 → apply (list と合意の表)。
# 走り直し: 済んだ dump (dump_check.json)・fit (models/<arm>.pkl) は飛ばす。後段 (再生・採点) は別に。
# usage: CASMI_OWNER=PROP-124 nohup scripts/notify_run.sh p124-c data/processed/p124/logs/c.log -- bash scripts/p124_c_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
L=$(realpath data)/processed/p124/logs; mkdir -p $L
CLAIM="$(cd "$(git rev-parse --git-common-dir)" && pwd)/gpu_claim"
getgpu() { local t G; for t in $(seq 1 180); do G=$(scripts/gpu_pick.sh 2>/dev/null) && { echo $G; return 0; }; sleep 60; done; return 1; }
dumpw() {  # lanes...
  local G ln; G=$(getgpu) || { echo "GPU が 3 h 空かない ($*)"; return 1; }
  for ln in "$@"; do
    touch $CLAIM/$G
    echo "=== $(date '+%F %T') GPU $G dump $ln"
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 10 .venv_fwd/bin/python scripts/p124_e2.py --stage dump --lane $ln \
      > $L/dump_$ln.log 2>&1 || { echo "dump $ln FAILED (log $L/dump_$ln.log)"; tail -n 5 $L/dump_$ln.log | cut -c1-600; return 1; }
    grep -h "\[p124 e2.*dump" $L/dump_$ln.log | cut -c1-400
  done
}
fitw() {  # arms...
  local a
  for a in "$@"; do
    CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p124_e2.py --stage fit --arm $a \
      > $L/fit_$a.log 2>&1 || { echo "fit $a FAILED (log $L/fit_$a.log)"; tail -n 5 $L/fit_$a.log | cut -c1-600; return 1; }
    grep -h "\[p124 e2.*fit" $L/fit_$a.log | cut -c1-300
  done
}
dumpw j_c1np mm2a_0 > $L/dw1.log 2>&1 & d1=$!; sleep 70
dumpw j_c1x > $L/dw2.log 2>&1 & d2=$!; sleep 70
dumpw mm2a_1 mm2a_2 > $L/dw3.log 2>&1 & d3=$!
fitw base f1 f3 > $L/fw1.log 2>&1 & f1=$!
fitw f0 f2 f4 > $L/fw2.log 2>&1 & f2=$!
rc=0; for p in $d1 $d2 $d3 $f1 $f2; do wait $p || rc=1; done
cat $L/dw1.log $L/dw2.log $L/dw3.log $L/fw1.log $L/fw2.log
[ $rc = 0 ] || { echo "CHAIN_FAILED dump/fit"; exit 1; }
CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p124_e2.py --stage apply > $L/apply.log 2>&1 \
  || { echo "CHAIN_FAILED apply (log $L/apply.log)"; tail -n 5 $L/apply.log | cut -c1-800; exit 1; }
grep -h "apply" $L/apply.log | cut -c1-400
echo "p124 c chain ALL DONE $(date '+%F %T')"

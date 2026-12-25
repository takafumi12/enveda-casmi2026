#!/usr/bin/env bash
# PROP-083: engine 1 の腕 (n6,n12,n20,n30,n20c) を 3 panel で並走 (5 process × 6 コア = 30 コア、GPU 1-3)。
#   nohup scripts/notify_run.sh p083-engine data/processed/p083/logs/engine_chain.log -- bash scripts/p083_engine_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
L=data/processed/p083/logs; mkdir -p $L
run() {  # gpu first panel chunk
  CUDA_VISIBLE_DEVICES=$1 CASMI_MEM_GB=0 CASMI_CPU_FIRST=$2 scripts/run_limited.sh --cores 6 \
    .venv_fwd/bin/python scripts/p083_e1gen.py --stage engine --panel $3 --chunk $4 > $L/engine_$3_${4/\//of}.log 2>&1
}
run 1 8 e180_rest1172 0/2 & p1=$!
run 2 14 e180_rest1172 1/2 & p2=$!
run 3 20 e180_400 0/1 & p3=$!
run 3 26 mb116 0/2 & p4=$!
run 1 32 mb116 1/2 & p5=$!
rc=0
for p in $p1 $p2 $p3 $p4 $p5; do wait $p || rc=1; done
for f in e180_rest1172/c0of2 e180_rest1172/c1of2 e180_400/c0of1 mb116/c0of2 mb116/c1of2; do
  [ -s data/processed/p083/engine/$f/p083_engine.pkl ] || { echo "MISSING $f"; rc=1; }
done
echo "engine chain rc=$rc"
exit $rc

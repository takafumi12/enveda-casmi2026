#!/usr/bin/env bash
# sim1x: v1 engine (v3.6 backbone) simulation with fe_v4 contexts; resumable. SHARDS / NSHARD env.
cd /c/Users/omen/Desktop/envedaCasmi || exit 1
export PYTHONIOENCODING=utf-8 NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
NSHARD=${NSHARD:-6}; SHARDS=${SHARDS:-$(seq -s ' ' 0 $((NSHARD-1)))}
mkdir -p work/analysis/v1fe/sim1x
for s in $SHARDS; do
  nohup python work/analysis/fe_v4/simulate_v1ctx.py --out work/analysis/v1fe/sim1x/rows --ctx work/analysis/v1fe/sim1x/ctx \
      --shard $s --nshard $NSHARD >> work/analysis/v1fe/sim1x/log_$s.txt 2>&1 &
  echo "$s $! $(date '+%F %T')" >> work/analysis/v1fe/sim1x/pids.txt
  sleep 15
done

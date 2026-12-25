#!/usr/bin/env bash
# replay sim10_s2 queries -> fe_v4/ctx (resumable, re-partitionable). ROWS=<prefix> NW=<workers> [PARTS=1]
cd /c/Users/omen/Desktop/envedaCasmi || exit 1
export PYTHONIOENCODING=utf-8 NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
ROWS=${ROWS:-work/analysis/engine_v6/sim10_s2/rows}; NW=${NW:-6}
EXTRA=""; [ -n "$PARTS" ] && EXTRA="--allow_parts"
for w in $(seq 0 $((NW-1))); do
  nohup python work/analysis/fe_v4/replay_ctx.py --rows $ROWS --worker $w --nworker $NW --chunk 60 $EXTRA >> work/analysis/fe_v4/replay_w$w.log 2>&1 &
  echo "$w $! $(date '+%F %T') rows=$ROWS nw=$NW" >> work/analysis/fe_v4/replay_pids.txt
  sleep 15
done

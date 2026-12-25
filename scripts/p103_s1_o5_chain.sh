#!/usr/bin/env bash
# PROP-103 段 1 O5: 自前の rank_train (seed 0・1、CPU) と engine 2 の再走 (pv の X の dump つき、GPU 1 枚) を並走 → 腕 base・o5s0・o5s1 の
# ranker (a) と list (CPU)。済んだ段は飛ばす (rows は rank_train.npz、run は p103_check.json で判定)。
#   python3 scripts/attention.py claim p103-s1-o5 --owner PROP-103
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s1-o5 data/processed/p103/logs/o5.log -- scripts/p103_s1_o5_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103
L=$D/logs
mkdir -p $L $D/o5/rows $D/e2o5
rows() {
  local s=$1
  if [ -s $D/o5/rows/seed$s/rank_train.npz ]; then echo "rows seed $s 済み"; return 0; fi
  echo "=== $(date '+%F %T') o5 feat seed $s"
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_o5rows.py --stage feat --seed $s \
    > $L/o5rows_feat$s.log 2>&1 || { tail -n 30 $L/o5rows_feat$s.log; return 1; }
  grep '\[o5\]' $L/o5rows_feat$s.log | cut -c1-400
  echo "=== $(date '+%F %T') o5 label seed $s"
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p103_s1_o5rows.py --stage label --seed $s \
    > $L/o5rows_label$s.log 2>&1 || { tail -n 30 $L/o5rows_label$s.log; return 1; }
  grep '\[o5 label\]' $L/o5rows_label$s.log | cut -c1-400
  test -s $D/o5/rows/seed$s/rank_train.npz
  echo "=== $(date '+%F %T') rows seed $s DONE"
}
pick() { for k in $(seq 1 120); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
run() {
  for p in e180_400 mb116; do
    if [ -s $D/e2o5/rep/e2k25/$p/p103_check.json ]; then echo "run $p 済み"; continue; fi
    G=$(pick)
    echo "=== $(date '+%F %T') e2o5 run $p (GPU $G)"
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 NUMBA_NUM_THREADS=12 scripts/run_limited.sh --cores 12 .venv_fwd/bin/python \
      scripts/p103_s1_e2o5.py --stage run --panel $p > $L/e2o5_run_$p.log 2>&1 || { tail -n 30 $L/e2o5_run_$p.log; return 1; }
    grep '^\[p103 e2o5 run\]' $L/e2o5_run_$p.log | cut -c1-500
  done
  echo "=== $(date '+%F %T') e2o5 run DONE"
}
rows 0 > $L/o5_rows0.log 2>&1 &
P0=$!
sleep 30
rows 1 > $L/o5_rows1.log 2>&1 &
P1=$!
run > $L/o5_run.log 2>&1 &
P2=$!
rc=0
wait $P0 || rc=1
wait $P1 || rc=1
wait $P2 || rc=1
cat $L/o5_rows0.log $L/o5_rows1.log $L/o5_run.log | grep -v '^\[run_limited\]' | cut -c1-400
[ $rc -eq 0 ] || { echo "FAILED"; exit 1; }
echo "=== $(date '+%F %T') e2o5 arms"
CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p103_s1_e2o5.py --stage arms \
  > $L/e2o5_arms.log 2>&1 || { tail -n 30 $L/e2o5_arms.log; exit 1; }
grep '^\[p103 e2o5 arms\]' $L/e2o5_arms.log | cut -c1-500
echo "=== $(date '+%F %T') DONE"

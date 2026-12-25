#!/usr/bin/env bash
# PROP-103 段 1 O6: 自前の模擬の行を seed 0・1 で並走 (feat → label)。済んだ集合・seed は飛ばす。
#   python3 scripts/attention.py claim p103-s1-o6rows --owner PROP-103
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s1-o6rows data/processed/p103/logs/o6rows.log -- scripts/p103_s1_o6rows_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103
L=$D/logs
one() {
  local s=$1
  if [ -s $D/o6/rows/seed$s/sim_rank_rows_nofp.npz ]; then echo "seed $s 済み"; return 0; fi
  echo "=== $(date '+%F %T') feat seed $s"
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_o6rows.py --stage feat --seed $s \
    > $L/o6rows_feat$s.log 2>&1 || { tail -n 30 $L/o6rows_feat$s.log; return 1; }
  grep '\[o6\]' $L/o6rows_feat$s.log | cut -c1-300
  echo "=== $(date '+%F %T') label seed $s"
  CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p103_s1_o6rows.py --stage label --seed $s \
    > $L/o6rows_label$s.log 2>&1 || { tail -n 30 $L/o6rows_label$s.log; return 1; }
  grep '\[o6 label\]' $L/o6rows_label$s.log | cut -c1-300
  test -s $D/o6/rows/seed$s/sim_rank_rows_nofp.npz
  echo "=== $(date '+%F %T') seed $s DONE"
}
one 0 > $L/o6rows_s0.log 2>&1 &
P0=$!
sleep 30
one 1 > $L/o6rows_s1.log 2>&1 &
P1=$!
rc=0
wait $P0 || rc=1
wait $P1 || rc=1
cat $L/o6rows_s0.log $L/o6rows_s1.log | grep -v '^\[run_limited\]' | cut -c1-300
[ $rc -eq 0 ] || { echo "FAILED"; exit 1; }
echo "=== $(date '+%F %T') DONE"

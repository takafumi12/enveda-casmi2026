#!/usr/bin/env bash
# PROP-103 段 1 O6 の jnp_c1: 並走 3 lane (各 GPU 1 枚・~2 h)
#   floor : PROP-102 の NB casmi26-p102q をそのまま回し直す (p102 の c1 own3d_fix_q と比べて c1 の床)
#   o6s0/o6s1 : ranker (b) の学習行だけ自前 (scripts/p103_s1_c1nb6.py の NB と資産の写し)
# 前段: scripts/p103_s1_c1nb6.py は済み。済んだ lane は飛ばす (submission.csv で判定)。
#   python3 scripts/attention.py claim p103-s1-o6c1 --owner PROP-103
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s1-o6c1 data/processed/p103/logs/o6c1.log -- scripts/p103_s1_o6c1.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103
L=$D/logs
COMP=data/processed/p093/diag/jnp_c1/comp
H17='# all molecules -> base lists'
NB102=$(realpath data)/processed/p102/nb/casmi26-p102q/casmi26-p102q.ipynb
test -s $NB102 && test -s data/processed/p102/c1/own3d_fix_capture.pkl
for s in 0 1; do test -s $D/nb/casmi26-p103o6s$s/casmi26-p103o6s$s.ipynb && test -d $D/o6/assets71_s$s; done
pick() { for k in $(seq 1 240); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
lane() {   # lane <name> <nb> [extra --input ...]
  local nm=$1 nb=$2; shift 2
  if [ -s $D/c1/o6$nm/kroot/kaggle/working/submission.csv ]; then echo "c1 o6$nm 済み"; return 0; fi
  G=$(pick)
  echo "=== $(date '+%F %T') c1 o6$nm (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p096_nbrun.py \
    --nb $nb --comp $COMP --work $D/c1/o6$nm \
    --input casmi26-p096-q=data/processed/kaggle_assets/casmi26-p096-q "$@" \
    --inject "$H17=data/processed/p102/c1/own3d_fix_capture.pkl" \
    --soft '# [PROP-026 追加] 段の健全性' --soft-from data/processed/p102/c1/own3d_fix_q/run.json > $L/o6c1_$nm.log 2>&1 || { tail -n 30 $L/o6c1_$nm.log; return 1; }
  grep -h "HEALTH_OK\|HEALTH_FAIL\|BIO_OK\|BIO_FAIL\|PCL_OK\|PCL_FAIL" $D/c1/o6$nm/run.log | cut -c1-200 || true
  test -s $D/c1/o6$nm/kroot/kaggle/working/submission.csv
  echo "=== $(date '+%F %T') c1 o6$nm DONE"
}
lane s0 $D/nb/casmi26-p103o6s0/casmi26-p103o6s0.ipynb --input casmi26-p071-assets=$D/o6/assets71_s0 > $L/o6c1_lane_s0.log 2>&1 &
P0=$!
sleep 90     # gpu_pick の予約が重ならないように
lane s1 $D/nb/casmi26-p103o6s1/casmi26-p103o6s1.ipynb --input casmi26-p071-assets=$D/o6/assets71_s1 > $L/o6c1_lane_s1.log 2>&1 &
P1=$!
sleep 90
lane floor $NB102 > $L/o6c1_lane_floor.log 2>&1 &
P2=$!
rc=0
wait $P0 || { echo "lane s0 FAILED"; rc=1; }
wait $P1 || { echo "lane s1 FAILED"; rc=1; }
wait $P2 || { echo "lane floor FAILED"; rc=1; }
cat $L/o6c1_lane_s0.log $L/o6c1_lane_s1.log $L/o6c1_lane_floor.log | grep -v '^\[run_limited\]' | cut -c1-400
[ $rc -eq 0 ] || exit 1
echo "=== $(date '+%F %T') DONE"

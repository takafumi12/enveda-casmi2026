#!/usr/bin/env bash
# PROP-102 段 3 (p102-s3-rule) の chain。前段の train (scripts/p102_s3.py --stage train) は済んでいる前提。
#   lists → capture → 並走: lane c1m (主 own3d_fix_q の jnp_c1、GPU ~2 h) / lane c1d (記述 own3d_q → feD_fix_jh_q、GPU ~4 h、
#   失敗は欠測として続ける) / lane replay (cands → gpu → replay e180_400・mb116、5 腕) → 採点 (scripts/p102_s3_score.py)
#   python3 scripts/attention.py claim p102-s3 --owner PROP-102
#   CASMI_OWNER=PROP-102 nohup scripts/notify_run.sh p102-s3 data/processed/p102/logs/s3_chain.log -- scripts/p102_s3_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p102/logs
COMP=data/processed/p093/diag/jnp_c1/comp
H17='# all molecules -> base lists'
NB=data/processed/p102/nb/casmi26-p102q/casmi26-p102q.ipynb
test -s $NB && test -s data/processed/p102/rankers/own3d_fix.pkl && test -s data/processed/p102/rankers/feD_fix_jh.pkl
echo "=== $(date '+%F %T') lists"
CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p102_s3.py --stage lists > $L/s3_lists.log 2>&1 || { tail -n 30 $L/s3_lists.log; exit 1; }
grep '^\[p102 s3\]' $L/s3_lists.log | cut -c1-400
echo "=== $(date '+%F %T') capture"
CUDA_VISIBLE_DEVICES= scripts/run_limited.sh --cores 2 .venv_fwd/bin/python scripts/p102_s3.py --stage capture > $L/s3_capture.log 2>&1 || { tail -n 30 $L/s3_capture.log; exit 1; }
grep '^\[p102 s3\]' $L/s3_capture.log | cut -c1-300
pick() { for k in $(seq 1 180); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
c1() {  # $1 = 腕 (c1 の出力名)、$2 = ranker (capture 名)
  G=$(pick)
  echo "=== $(date '+%F %T') c1 $1 (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p096_nbrun.py \
    --nb $NB --comp $COMP --work data/processed/p102/c1/$1 \
    --input casmi26-p096-q=data/processed/kaggle_assets/casmi26-p096-q --inject "$H17=data/processed/p102/c1/$2_capture.pkl" \
    --soft '# [PROP-026 追加] 段の健全性' --soft-from data/processed/p100/c1/own_d/run.json > $L/s3_c1_$1.log 2>&1 || { tail -n 30 $L/s3_c1_$1.log; return 1; }
  grep -h "HEALTH_OK\|HEALTH_FAIL" data/processed/p102/c1/$1/run.log | cut -c1-200
  echo "=== $(date '+%F %T') c1 $1 DONE"
}
lane_c1m() { c1 own3d_fix_q own3d_fix; }
lane_c1d() { c1 own3d_q own3d || echo "c1 own3d_q FAILED (記述、欠測)"; c1 feD_fix_jh_q feD_fix_jh || echo "c1 feD_fix_jh_q FAILED (記述、欠測)"; }
lane_replay() {
  echo "=== $(date '+%F %T') cands"
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_s3_replay.py --stage cands > $L/s3_cands.log 2>&1 || { tail -n 30 $L/s3_cands.log; return 1; }
  grep '^\[p102 s3 cands\]' $L/s3_cands.log | cut -c1-500
  G=$(pick)
  echo "=== $(date '+%F %T') gpu (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_s3_replay.py --stage gpu > $L/s3_gpu.log 2>&1 || { tail -n 30 $L/s3_gpu.log; return 1; }
  grep '^\[p096 gpu\]' $L/s3_gpu.log | cut -c1-300
  for p in e180_400 mb116; do
    echo "=== $(date '+%F %T') replay $p"
    CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_s3_replay.py --stage replay --panel $p \
      > $L/s3_replay_$p.log 2>&1 || { tail -n 30 $L/s3_replay_$p.log; return 1; }
    grep '^\[p102 s3 replay\]' $L/s3_replay_$p.log | cut -c1-300
  done
  echo "=== $(date '+%F %T') replay DONE"
}
lane_c1m > $L/s3_lane_c1m.log 2>&1 &
P1=$!
sleep 90     # gpu_pick の予約が重ならないように
lane_c1d > $L/s3_lane_c1d.log 2>&1 &
P3=$!
sleep 90
lane_replay > $L/s3_lane_replay.log 2>&1 &
P2=$!
rc=0
wait $P1 || { echo "lane c1m FAILED"; tail -n 20 $L/s3_lane_c1m.log; rc=1; }
wait $P2 || { echo "lane replay FAILED"; tail -n 20 $L/s3_lane_replay.log; rc=1; }
wait $P3 || true
cat $L/s3_lane_c1m.log $L/s3_lane_c1d.log $L/s3_lane_replay.log
[ $rc = 0 ] || exit 1
echo "=== $(date '+%F %T') score"
CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p102_s3_score.py > $L/s3_score.log 2>&1 || { tail -n 30 $L/s3_score.log; exit 1; }
grep '^\[p102 s3\]' $L/s3_score.log | cut -c1-400
echo "=== $(date '+%F %T') DONE"

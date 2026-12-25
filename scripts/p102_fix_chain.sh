#!/usr/bin/env bash
# PROP-102 p102-fix-rule の段 0 の測り直し (p102-s0fix) の chain。前段 (scripts/p102_fix.py の train・lists・capture) は済んでいる前提。
#   lane c1    : jnp_c1 を最終の水準で (NB = p102-s0 と同じ枠 Q の NB、cell 17 は own_d_fix の capture を inject、GPU ~1.7-3.4 h)
#   lane replay: 全段の再生 (cands → gpu → replay e180_400・mb116、腕 none・own_d_q・own_d_q_fix)
#   最後に採点と probe の帯 (scripts/p102_fix_score.py)
#   python3 scripts/attention.py claim p102-fix --owner PROP-102
#   CASMI_OWNER=PROP-102 nohup scripts/notify_run.sh p102-fix data/processed/p102/logs/fix_chain.log -- scripts/p102_fix_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p102/logs
COMP=data/processed/p093/diag/jnp_c1/comp
H17='# all molecules -> base lists'
NB=data/processed/p102/nb/casmi26-p102q/casmi26-p102q.ipynb
PK=data/processed/p102/c1/own_d_fix_capture.pkl
test -s $NB && test -s $PK && test -s data/processed/p102/lists/own_d_fix/mb116.json
pick() { for k in $(seq 1 180); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
lane_c1() {
  G=$(pick)
  echo "=== $(date '+%F %T') c1 own_d_q_fix (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p096_nbrun.py \
    --nb $NB --comp $COMP --work data/processed/p102/c1/own_d_q_fix \
    --input casmi26-p096-q=data/processed/kaggle_assets/casmi26-p096-q --inject "$H17=$PK" \
    --soft '# [PROP-026 追加] 段の健全性' --soft-from data/processed/p100/c1/own_d/run.json > $L/fix_c1.log 2>&1 || { tail -n 30 $L/fix_c1.log; return 1; }
  grep -h "HEALTH_OK\|HEALTH_FAIL" data/processed/p102/c1/own_d_q_fix/run.log | cut -c1-200
  echo "=== $(date '+%F %T') c1 DONE"
}
lane_replay() {
  echo "=== $(date '+%F %T') cands"
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_fix_replay.py --stage cands > $L/fix_cands.log 2>&1 || { tail -n 30 $L/fix_cands.log; return 1; }
  grep '^\[p102 fix cands\]' $L/fix_cands.log | cut -c1-400
  G=$(pick)
  echo "=== $(date '+%F %T') gpu (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_fix_replay.py --stage gpu > $L/fix_gpu.log 2>&1 || { tail -n 30 $L/fix_gpu.log; return 1; }
  grep '^\[p096 gpu\]' $L/fix_gpu.log | cut -c1-300
  for p in e180_400 mb116; do
    echo "=== $(date '+%F %T') replay $p"
    CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_fix_replay.py --stage replay --panel $p \
      > $L/fix_replay_$p.log 2>&1 || { tail -n 30 $L/fix_replay_$p.log; return 1; }
    grep '^\[p102 fix replay\]' $L/fix_replay_$p.log | cut -c1-300
  done
  echo "=== $(date '+%F %T') replay DONE"
}
lane_c1 > $L/fix_lane_c1.log 2>&1 &
P1=$!
sleep 90     # gpu_pick の予約が重ならないように
lane_replay > $L/fix_lane_replay.log 2>&1 &
P2=$!
rc=0
wait $P1 || { echo "lane c1 FAILED"; tail -n 20 $L/fix_lane_c1.log; rc=1; }
wait $P2 || { echo "lane replay FAILED"; tail -n 20 $L/fix_lane_replay.log; rc=1; }
cat $L/fix_lane_c1.log $L/fix_lane_replay.log
[ $rc = 0 ] || exit 1
echo "=== $(date '+%F %T') score"
CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p102_fix_score.py > $L/fix_score.log 2>&1 || { tail -n 30 $L/fix_score.log; exit 1; }
grep '^\[p102 s0fix\]' $L/fix_score.log | cut -c1-400
echo "=== $(date '+%F %T') DONE"

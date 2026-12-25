#!/usr/bin/env bash
# PROP-103 段 1 O5 の残り: 並走 3 lane → 採点
#   lane c1s0 / c1s1 : jnp_c1 (NB casmi26-p103o5s<seed> = p102q の rank_train.npz の sha256 だけ替えた版、資産の写し o5/assets71_s<seed>、各 GPU 1 枚 ~2 h)
#   lane replay      : 再生 stage cands → 足りない GL/ICE を GPU で → replay e180_400・mb116 (scripts/p103_s1_replay5.py)
#   → 採点 scripts/p103_s1_o5_score.py (c1 の床は O6 の c1/o6floor を使う、回し直さない)
# 前段: chain p103-s1-o5 (腕の eng_lists・合意の表) と scripts/p103_s1_c1nb5.py は済み。済んだ段は飛ばす。
#   python3 scripts/attention.py claim p103-s1-o5rest --owner PROP-103
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s1-o5rest data/processed/p103/logs/o5_rest.log -- scripts/p103_s1_o5_rest.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103
L=$D/logs
COMP=data/processed/p093/diag/jnp_c1/comp
H17='# all molecules -> base lists'
for a in o5s0 o5s1; do for p in e180_400 mb116; do test -s $D/e2o5/$a/e2k25/$p/p086_agree.json; done; done
test -s data/processed/p102/c1/own3d_fix_capture.pkl && test -s $D/c1/o6floor/kroot/kaggle/working/submission.csv
for s in 0 1; do test -s $D/nb/casmi26-p103o5s$s/casmi26-p103o5s$s.ipynb && test -d $D/o5/assets71_s$s; done
pick() { for k in $(seq 1 240); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
lane_c1() {   # lane_c1 <seed>
  local s=$1 nm=o5s$1
  if [ -s $D/c1/$nm/kroot/kaggle/working/submission.csv ]; then echo "c1 $nm 済み"; return 0; fi
  G=$(pick)
  echo "=== $(date '+%F %T') c1 $nm (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p096_nbrun.py \
    --nb $D/nb/casmi26-p103$nm/casmi26-p103$nm.ipynb --comp $COMP --work $D/c1/$nm \
    --input casmi26-p096-q=data/processed/kaggle_assets/casmi26-p096-q --input casmi26-p071-assets=$D/o5/assets71_s$s \
    --inject "$H17=data/processed/p102/c1/own3d_fix_capture.pkl" \
    --soft '# [PROP-026 追加] 段の健全性' --soft-from data/processed/p102/c1/own3d_fix_q/run.json > $L/o5c1_$nm.log 2>&1 || { tail -n 30 $L/o5c1_$nm.log; return 1; }
  grep -h "HEALTH_OK\|HEALTH_FAIL\|BIO_OK\|BIO_FAIL\|PCL_OK\|PCL_FAIL" $D/c1/$nm/run.log | cut -c1-200 || true
  test -s $D/c1/$nm/kroot/kaggle/working/submission.csv
  echo "=== $(date '+%F %T') c1 $nm DONE"
}
lane_replay() {
  if [ ! -s $D/replay_o5/cands/mb116/missing.json ]; then
    echo "=== $(date '+%F %T') cands"
    CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_replay5.py --stage cands \
      > $L/o5_cands.log 2>&1 || { tail -n 30 $L/o5_cands.log; return 1; }
    grep '^\[p103 o5 cands\]' $L/o5_cands.log | cut -c1-700
  fi
  if [ ! -s $D/replay_o5/add/mb116/gpu_meta.json ]; then
    G=$(pick)
    echo "=== $(date '+%F %T') gpu (GPU $G)"
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_replay5.py --stage gpu > $L/o5_gpu.log 2>&1 || { tail -n 30 $L/o5_gpu.log; return 1; }
    grep '^\[p096 gpu\]' $L/o5_gpu.log | cut -c1-300
  fi
  for p in e180_400 mb116; do
    if [ -s $D/replay_o5/replay/$p/p103_variants.parquet ]; then echo "replay $p 済み"; continue; fi
    echo "=== $(date '+%F %T') replay $p"
    CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_replay5.py --stage replay --panel $p \
      > $L/o5_replay_$p.log 2>&1 || { tail -n 30 $L/o5_replay_$p.log; return 1; }
    grep '^\[p103 o5 replay\]' $L/o5_replay_$p.log | cut -c1-400
  done
  echo "=== $(date '+%F %T') replay DONE"
}
lane_c1 0 > $L/o5rest_lane_c1s0.log 2>&1 &
P0=$!
sleep 90     # gpu_pick の予約が重ならないように
lane_c1 1 > $L/o5rest_lane_c1s1.log 2>&1 &
P1=$!
sleep 90
lane_replay > $L/o5rest_lane_replay.log 2>&1 &
P2=$!
rc=0
wait $P0 || { echo "lane c1s0 FAILED"; rc=1; }
wait $P1 || { echo "lane c1s1 FAILED"; rc=1; }
wait $P2 || { echo "lane replay FAILED"; rc=1; }
cat $L/o5rest_lane_c1s0.log $L/o5rest_lane_c1s1.log $L/o5rest_lane_replay.log | grep -v '^\[run_limited\]' | cut -c1-400
[ $rc -eq 0 ] || exit 1
echo "=== $(date '+%F %T') score"
CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s1_o5_score.py > $L/o5_score.log 2>&1 || { tail -n 30 $L/o5_score.log; exit 1; }
grep -E '^(o5s0|o5s1|floor_c1) |^\[p103 o5\]' $L/o5_score.log | cut -c1-700
echo "=== $(date '+%F %T') DONE"

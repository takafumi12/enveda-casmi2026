#!/usr/bin/env bash
# PROP-103 段 1 O3O8 の残り: 並走 lane c1 (jnp_c1 を engine 2 の pool だけ自前の NB で、GPU ~2 h) / lane replay (足りない GL/ICE を GPU で →
# 再生 e180_400・mb116) → 採点 (scripts/p103_s1_o38_score.py)。
# 前段: scripts/p103_s1_replay38.py --stage cands・scripts/p103_s1_c1nb38.py は済み。
#   python3 scripts/attention.py claim p103-s1-o38rest --owner PROP-103
#   CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s1-o38rest data/processed/p103/logs/o38_rest.log -- scripts/p103_s1_o38_rest.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103
L=$D/logs
COMP=data/processed/p093/diag/jnp_c1/comp
H17='# all molecules -> base lists'
NB=$D/nb/casmi26-p103o38/casmi26-p103o38.ipynb
test -s $NB && test -d $D/o38/assets71 && test -s $D/replay_o38/cands/e180_400/missing.json && test -s $D/replay_o38/cands/mb116/missing.json
test -s data/processed/p102/c1/own3d_fix_capture.pkl
pick() { for k in $(seq 1 180); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
lane_c1() {
  if [ -s $D/c1/o38/kroot/kaggle/working/submission.csv ]; then echo "c1 済み"; return 0; fi
  G=$(pick)
  echo "=== $(date '+%F %T') c1 o38 (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p096_nbrun.py \
    --nb $NB --comp $COMP --work $D/c1/o38 \
    --input casmi26-p096-q=data/processed/kaggle_assets/casmi26-p096-q \
    --input casmi26-p071-assets=$D/o38/assets71 \
    --input casmi26-pubchemlite-cc0-candidate-fingerprints=$D/o8/c10/casmi26-pubchemlite-cc0-candidate-fingerprints \
    --inject "$H17=data/processed/p102/c1/own3d_fix_capture.pkl" \
    --soft '# [PROP-026 追加] 段の健全性' --soft-from data/processed/p102/c1/own3d_fix_q/run.json > $L/o38_c1.log 2>&1 || { tail -n 30 $L/o38_c1.log; return 1; }
  grep -h "HEALTH_OK\|HEALTH_FAIL\|BIO_OK\|BIO_FAIL\|PCL_OK\|PCL_FAIL" $D/c1/o38/run.log | cut -c1-200 || true
  test -s $D/c1/o38/kroot/kaggle/working/submission.csv
  echo "=== $(date '+%F %T') c1 o38 DONE"
}
lane_replay() {
  if [ ! -s $D/replay_o38/add/mb116/gpu_meta.json ]; then
    G=$(pick)
    echo "=== $(date '+%F %T') gpu (GPU $G)"
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_replay38.py --stage gpu > $L/o38_gpu.log 2>&1 || { tail -n 30 $L/o38_gpu.log; return 1; }
    grep '^\[p096 gpu\]' $L/o38_gpu.log | cut -c1-300
  fi
  for p in e180_400 mb116; do
    if [ -s $D/replay_o38/replay/$p/p103_variants.parquet ]; then echo "replay $p 済み"; continue; fi
    echo "=== $(date '+%F %T') replay $p"
    CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_replay38.py --stage replay --panel $p \
      > $L/o38_replay_$p.log 2>&1 || { tail -n 30 $L/o38_replay_$p.log; return 1; }
    grep '^\[p103 o38 replay\]' $L/o38_replay_$p.log | cut -c1-400
  done
  echo "=== $(date '+%F %T') replay DONE"
}
lane_replay > $L/o38_lane_replay.log 2>&1 &
P2=$!
sleep 90     # gpu_pick の予約が重ならないように
lane_c1 > $L/o38_lane_c1.log 2>&1 &
P1=$!
rc=0
wait $P2 || { echo "lane replay FAILED"; tail -n 20 $L/o38_lane_replay.log; rc=1; }
wait $P1 || { echo "lane c1 FAILED"; tail -n 20 $L/o38_lane_c1.log; rc=1; }
cat $L/o38_lane_c1.log $L/o38_lane_replay.log | grep -v '^\[run_limited\]' | cut -c1-400
[ $rc -eq 0 ] || exit 1
echo "=== $(date '+%F %T') score"
CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s1_o38_score.py > $L/o38_score.log 2>&1 || { tail -n 30 $L/o38_score.log; exit 1; }
grep -E '^(o38|o38_g2none|g2fill) |^\[p103 o38\]' $L/o38_score.log | cut -c1-700
echo "=== $(date '+%F %T') DONE"

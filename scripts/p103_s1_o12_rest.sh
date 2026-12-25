#!/usr/bin/env bash
# PROP-103 段 1 O1O2 の残り: 並走 lane c1 (jnp_c1 を自前の枠の NB で、GPU ~2 h) / lane replay (足りない GL/ICE を GPU で →
# engine 2 の合意の表 (scripts/p103_s1_e2ag_chain.sh、別に走行中) の 4 本を待つ → 再生 e180_400・mb116) → 採点 (scripts/p103_s1_o12_score.py)。
# 前段: scripts/p103_s1_replay.py --stage cands は済み。E2AG_PID = 合意の表の chain の pid (落ちたら待ちを止める)。
#   python3 scripts/attention.py claim p103-s1-o12rest --owner PROP-103
#   E2AG_PID=<pid> CASMI_OWNER=PROP-103 nohup scripts/notify_run.sh p103-s1-o12rest data/processed/p103/logs/o12_rest.log -- scripts/p103_s1_o12_rest.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
D=$(realpath data)/processed/p103
L=$D/logs
COMP=data/processed/p093/diag/jnp_c1/comp
H17='# all molecules -> base lists'
NB=$D/nb/casmi26-p103o12/casmi26-p103o12.ipynb
test -s $NB && test -s $D/replay_o12/cands/e180_400/missing.json && test -s $D/replay_o12/cands/mb116/missing.json
test -s data/processed/p102/c1/own3d_fix_capture.pkl
pick() { for k in $(seq 1 180); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
lane_c1() {
  if [ -s $D/c1/o12/kroot/kaggle/working/submission.csv ]; then echo "c1 済み"; return 0; fi
  G=$(pick)
  echo "=== $(date '+%F %T') c1 o12 (GPU $G)"
  CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 16 .venv_fwd/bin/python scripts/p096_nbrun.py \
    --nb $NB --comp $COMP --work $D/c1/o12 \
    --input casmi26-p096-q=data/processed/kaggle_assets/casmi26-p096-q \
    --input casmi26-p103-o12-pctier=$D/o12/pctier --input casmi26-p103-o12-pop=$D/o12/pop \
    --inject "$H17=data/processed/p102/c1/own3d_fix_capture.pkl" \
    --soft '# [PROP-026 追加] 段の健全性' --soft-from data/processed/p100/c1/own_d/run.json > $L/o12_c1.log 2>&1 || { tail -n 30 $L/o12_c1.log; return 1; }
  grep -h "HEALTH_OK\|HEALTH_FAIL" $D/c1/o12/run.log | cut -c1-200 || true
  test -s $D/c1/o12/kroot/kaggle/working/submission.csv
  echo "=== $(date '+%F %T') c1 o12 DONE"
}
lane_replay() {
  if [ ! -s $D/replay_o12/add/mb116/gpu_meta.json ]; then
    G=$(pick)
    echo "=== $(date '+%F %T') gpu (GPU $G)"
    CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_replay.py --stage gpu > $L/o12_gpu.log 2>&1 || { tail -n 30 $L/o12_gpu.log; return 1; }
    grep '^\[p096 gpu\]' $L/o12_gpu.log | cut -c1-300
  fi
  echo "=== $(date '+%F %T') 合意の表を待つ"
  for k in $(seq 1 720); do
    n=0; for a in q o12; do for p in mb116 e180_400; do test -s $D/e2ag/$a/e2k25/$p/p103_check.json && n=$((n+1)); done; done
    [ $n -eq 4 ] && break
    if [ -n "${E2AG_PID:-}" ] && ! kill -0 "$E2AG_PID" 2>/dev/null; then
      n=0; for a in q o12; do for p in mb116 e180_400; do test -s $D/e2ag/$a/e2k25/$p/p103_check.json && n=$((n+1)); done; done
      [ $n -eq 4 ] && break
      echo "合意の表の chain が終わったのに 4 本そろわない ($n)"; return 1
    fi
    sleep 60
  done
  [ $n -eq 4 ] || { echo "合意の表の待ちが時間切れ ($n)"; return 1; }
  for p in e180_400 mb116; do
    if [ -s $D/replay_o12/replay/$p/p103_variants.parquet ]; then echo "replay $p 済み"; continue; fi
    echo "=== $(date '+%F %T') replay $p"
    CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p103_s1_replay.py --stage replay --panel $p \
      > $L/o12_replay_$p.log 2>&1 || { tail -n 30 $L/o12_replay_$p.log; return 1; }
    grep '^\[p103 o12 replay\]' $L/o12_replay_$p.log | cut -c1-400
  done
  echo "=== $(date '+%F %T') replay DONE"
}
lane_c1 > $L/o12_lane_c1.log 2>&1 &
P1=$!
sleep 90     # gpu_pick の予約が重ならないように
lane_replay > $L/o12_lane_replay.log 2>&1 &
P2=$!
rc=0
wait $P1 || { echo "lane c1 FAILED"; tail -n 20 $L/o12_lane_c1.log; rc=1; }
wait $P2 || { echo "lane replay FAILED"; tail -n 20 $L/o12_lane_replay.log; rc=1; }
cat $L/o12_lane_c1.log $L/o12_lane_replay.log | grep -v '^\[run_limited\]' | cut -c1-400
[ $rc -eq 0 ] || exit 1
echo "=== $(date '+%F %T') score"
CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p103_s1_o12_score.py > $L/o12_score.log 2>&1 || { tail -n 30 $L/o12_score.log; exit 1; }
grep -E '^(o12|ag_part|o12_vs_s3) |^\[p103 o12\]' $L/o12_score.log | cut -c1-700
echo "=== $(date '+%F %T') DONE"

#!/usr/bin/env bash
# PROP-099 縮めた判定 (i): 枠 (p099_frame_chain.sh の出力) を待って → w の選択 → 足りない GL/ICE → 全段の再生 → 読む。
#   nohup scripts/notify_run.sh p099-s1 data/processed/p099/logs/s1_chain.log -- scripts/p099_s1_chain.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p099/logs
F=data/processed/p099/frame
for k in $(seq 1 240); do
  [ -s $F/e180_400.json ] && [ -s $F/e180_rest1172.json ] && [ -s $F/mb116.json ] && break
  grep -lq "Traceback\|AssertionError" $L/frame_*.log 2>/dev/null && { echo "枠の chain が落ちた"; exit 1; }
  sleep 60
done
[ -s $F/e180_rest1172.json ] || { echo "枠が揃わない (時間切れ)"; exit 1; }
pick() { for k in $(seq 1 60); do g=$(scripts/gpu_pick.sh 2>/dev/null) && { echo "$g"; return 0; }; sleep 60; done; return 1; }
echo "=== $(date '+%F %T') select"
.venv/bin/python scripts/p099_replay.py --stage select
if .venv/bin/python -c "import json,sys; sys.exit(0 if json.load(open('experiments/evidence/p099-s1/i_select.json'))['w_star_is_zero'] else 1)"; then
  echo "=== w* = 0 → 再生なしで score"
  .venv/bin/python scripts/p099_replay.py --stage score
  echo "=== $(date '+%F %T') DONE"; exit 0
fi
echo "=== $(date '+%F %T') cands"
CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p099_replay.py --stage cands > $L/s1_cands.log 2>&1 || { tail -n 30 $L/s1_cands.log; exit 1; }
grep "p096 cands" $L/s1_cands.log | cut -c1-300
G=$(pick)
echo "=== $(date '+%F %T') gpu (GPU $G)"
CUDA_VISIBLE_DEVICES=$G CASMI_MEM_GB=0 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p099_replay.py --stage gpu > $L/s1_gpu.log 2>&1 || { tail -n 30 $L/s1_gpu.log; exit 1; }
grep "p096 gpu" $L/s1_gpu.log | cut -c1-300
for p in e180_400 e180_rest1172 mb116; do
  echo "=== $(date '+%F %T') replay $p"
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p099_replay.py --stage replay --panel $p \
    > $L/s1_replay_$p.log 2>&1 || { tail -n 30 $L/s1_replay_$p.log; exit 1; }
  tail -n 1 $L/s1_replay_$p.log | cut -c1-300
done
echo "=== $(date '+%F %T') score"
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p099_replay.py --stage score > $L/s1_score.log 2>&1 || { tail -n 30 $L/s1_score.log; exit 1; }
grep -E '"pass_i"|"passed"|"delta"' $L/s1_score.log | head -20
echo "=== $(date '+%F %T') DONE"

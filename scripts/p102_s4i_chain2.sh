#!/usr/bin/env bash
# PROP-102 段 4 の I6 の切り分けの続き (10-25): 1 回目の chain p102-s4i は採点の identity で落ちた
#   (replay の腕が s4i の add = 他の腕の候補の GL の点も使うので、c19 で GL の点が付いた候補の分子が replay_s4 と違う)。
#   → identity を replay_s4 と同じ入力で再生し直す stage idt (p102_s4i_replay.py) → 採点 (p102_s4i_score.py、identity は idt を見る)
#   python3 scripts/attention.py claim p102-s4i2 --owner PROP-102
#   CASMI_OWNER=PROP-102 nohup scripts/notify_run.sh p102-s4i2 data/processed/p102/logs/s4i2_chain.log -- scripts/p102_s4i_chain2.sh &
set -euo pipefail
cd "$(dirname "$0")/.."
L=data/processed/p102/logs; mkdir -p $L
pids=()
for p in e180_400 mb116; do
  echo "=== $(date '+%F %T') idt $p"
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p102_s4i_replay.py --stage idt --panel $p > $L/s4i_idt_$p.log 2>&1 &
  pids+=($!)
  sleep 30
done
rc=0; for x in "${pids[@]}"; do wait $x || rc=1; done
for p in e180_400 mb116; do grep '^\[p102 s4i idt\]' $L/s4i_idt_$p.log | cut -c1-300 || true; done
[ $rc -eq 0 ] || { for p in e180_400 mb116; do tail -n 20 $L/s4i_idt_$p.log; done; exit 1; }
echo "=== $(date '+%F %T') score"
CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv/bin/python scripts/p102_s4i_score.py > $L/s4i_score.log 2>&1 || { tail -n 30 $L/s4i_score.log; exit 1; }
grep '^\[p102 s4i\]\|^   ' $L/s4i_score.log | cut -c1-500
echo "=== $(date '+%F %T') DONE"

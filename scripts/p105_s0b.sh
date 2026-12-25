#!/usr/bin/env bash
# PROP-105 段 0 のやり直し (10-27 17:48 の p105-s0 FAILED の後): 線 P mb116 の r0 (前の runner の停止で落ちた) を走らせ直し、
# identity (base = p097 の腕 B) を meta.json で確かめてから p105_s0_chain.sh (add → r1 → 採点) に進む。notify_run.sh で起動 (tag p105-s0b)。
set -uo pipefail
cd "$(dirname "$0")/.."
D=data/processed/p105; L=$D/logs
if [ ! -f $D/replay_p/mb116_r0/need.json ]; then
  echo "=== $(date '+%F %T') 線 P mb116 r0"
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p105_replay_p.py --panel mb116 --name mb116_r0 > $L/p_mb_r0.log 2>&1
  rc=$?
  [ $rc -eq 0 ] || [ $rc -eq 3 ] || { echo "線 P mb116 r0 が rc $rc で落ちた"; tail -3 $L/p_mb_r0.log; exit $rc; }
fi
grep -h "CHECK" $L/p_mb_r0.log | cut -c1-300
python3 -c "import json,sys; c=json.load(open('$D/replay_p/mb116_r0/meta.json'))['check']; sys.exit(0 if c['identity'] is True else 4)" || { echo "線 P mb116 の identity が通らない"; exit 4; }
set -e
bash scripts/p105_s0_chain.sh

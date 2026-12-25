#!/usr/bin/env bash
# PROP-086 gate 0 段 0 (規則 experiments/evidence/p086-prereg/rules.json): 再生 3 panel 並走 (CPU、GPU なし) → 採点
#   nohup scripts/notify_run.sh p086-g0 data/processed/p086/logs/chain.log -- bash scripts/p086_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
L=data/processed/p086/logs; mkdir -p $L
fail() { echo "[p086] FAILED: $1"; [ -n "${2:-}" ] && tail -5 "$2"; exit 1; }
echo "[p086] start $(date)"
pids=""
for p in e180_400 e180_rest1172 mb116; do
  [ -s data/processed/p086/replay/$p/p086_variants.parquet ] && continue
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p086_replay.py --panel $p > $L/replay_$p.log 2>&1 & pids="$pids $!"
  sleep 5
done
rc=0; for p in $pids; do wait $p || rc=1; done
[ $rc = 0 ] || fail "replay (logs: $L/replay_*.log)"
echo "[p086] replay done $(date)"; grep -h "ALL DONE\|diff_vs_p076" $L/replay_*.log
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p086_score.py > $L/score.log 2>&1 || fail "score" $L/score.log
echo "[p086] score done $(date)"; grep -h "PASS\|verdict" $L/score.log | head -5

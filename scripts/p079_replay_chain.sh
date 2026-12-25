#!/usr/bin/env bash
# PROP-079: 再生の腕 (none / nofwd / lam0.5 / lam0.7 / lam1.3) を e180_rest1172 と mb116 で並走 (各 8 コア) → 3 panel そろったら採点 (16 コア)。
# e180_400 は先に単独で済ませた (identity の試験を兼ねる)
# 起動: nohup scripts/notify_run.sh p079-replay data/processed/p079/logs/replay_chain.log -- bash scripts/p079_replay_chain.sh &
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
pids=()
for p in e180_400 e180_rest1172 mb116; do
  if [ -s "data/processed/p079/replay/$p/p079_meta.json" ]; then echo "[p079-replay] $p は既にある → 飛ばす"; continue; fi
  first=$([ "$p" = mb116 ] && echo 40 || echo 48)
  echo "[p079-replay] $(date +%T) $p start"
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 CASMI_CPU_FIRST=$first scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p079_replay.py --panel "$p" > "data/processed/p079/logs/replay_$p.log" 2>&1 &
  pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
for p in e180_400 e180_rest1172 mb116; do tail -n 2 "data/processed/p079/logs/replay_$p.log" | cut -c1-400; done
[ $rc = 0 ] || { echo "[p079-replay] FAILED (replay)"; exit 1; }
for p in e180_400 e180_rest1172 mb116; do test -s "data/processed/p079/replay/$p/p079_meta.json"; done
echo "[p079-replay] $(date +%T) score start"
CASMI_MAX_WORKERS=16 CASMI_CPU_FIRST=40 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p079_score.py --stage arms > data/processed/p079/logs/score_arms.log 2>&1 || { echo "[p079-replay] FAILED (score)"; tail -5 data/processed/p079/logs/score_arms.log; exit 1; }
test -s experiments/evidence/p079-replay/arms.json
echo "[p079-replay] DONE"

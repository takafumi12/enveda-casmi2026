#!/usr/bin/env bash
# PROP-082 害の確認: 再生 4 腕 (none / d19g / d19 / d19ng) を 3 panel 並走 (各 8 コア) → 採点 (16 コア)。
# mb116 は対の logit の表 (data/processed/p082/pairs/mb116.parquet) ができるのを成果物で待つ。
# 起動: nohup scripts/notify_run.sh p082-replay data/processed/p082/logs/replay_chain.log -- bash scripts/p082_replay_chain.sh &
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
pids=()
for p in e180_400 e180_rest1172 mb116; do
  if [ -s "data/processed/p082/replay2/$p/p082_meta.json" ]; then echo "[p082-replay] $p は既にある → 飛ばす"; continue; fi
  first=$([ "$p" = e180_400 ] && echo 56 || ([ "$p" = mb116 ] && echo 64 || echo 72))
  (
    for i in $(seq 1 120); do [ -s "data/processed/p082/pairs/$p.parquet" ] && break; sleep 30; done
    test -s "data/processed/p082/pairs/$p.parquet"
    echo "[p082-replay] $(date +%T) $p start"
    CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 CASMI_CPU_FIRST=$first scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p082_replay.py --panel "$p" > "data/processed/p082/logs/replay2_$p.log" 2>&1
  ) &
  pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
for p in e180_400 e180_rest1172 mb116; do tail -n 2 "data/processed/p082/logs/replay2_$p.log" | cut -c1-400; done
[ $rc = 0 ] || { echo "[p082-replay] FAILED (replay)"; exit 1; }
for p in e180_400 e180_rest1172 mb116; do test -s "data/processed/p082/replay2/$p/p082_meta.json"; done
echo "[p082-replay] $(date +%T) score start"
CASMI_MAX_WORKERS=16 CASMI_CPU_FIRST=56 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p082_score.py --stage arms > data/processed/p082/logs/score_arms.log 2>&1 || { echo "[p082-replay] FAILED (score)"; tail -5 data/processed/p082/logs/score_arms.log; exit 1; }
test -s experiments/evidence/p082-g0/arms.json
echo "[p082-replay] DONE"

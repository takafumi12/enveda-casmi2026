#!/usr/bin/env bash
# PROP-076: 本線 p071 の全段の再生 (CPU)。e180_rest1172 と mb116 を並走 (各 8 コア)。e180_400 は先に単独で済ませた
# 起動: nohup scripts/notify_run.sh p076-replay data/processed/p076/logs/replay_chain.log -- bash scripts/p076_replay_chain.sh &
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
pids=()
for p in e180_400 e180_rest1172 mb116; do
  if [ -s "data/processed/p076/replay/$p/p076_meta.json" ]; then echo "[p076-replay] $p は既にある → 飛ばす"; continue; fi
  first=$([ "$p" = mb116 ] && echo 40 || echo 48)
  echo "[p076-replay] $(date +%T) $p start"
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 CASMI_CPU_FIRST=$first scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p076_funnel.py --stage replay --panel "$p" > "data/processed/p076/logs/replay_$p.log" 2>&1 &
  pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
for p in e180_400 e180_rest1172 mb116; do tail -n 1 "data/processed/p076/logs/replay_$p.log" | cut -c1-400; done
[ $rc = 0 ] || { echo "[p076-replay] FAILED"; exit 1; }
for p in e180_400 e180_rest1172 mb116; do test -s "data/processed/p076/replay/$p/p076_meta.json"; done
echo "[p076-replay] DONE"

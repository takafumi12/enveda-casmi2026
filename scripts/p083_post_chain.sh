#!/usr/bin/env bash
# PROP-083: engine の 5 本の pkl を待って cands → gpu (3 panel 並走) → replay (3 panel 並走) → score。
#   nohup scripts/notify_run.sh p083-post data/processed/p083/logs/post_chain2.log -- bash scripts/p083_post_chain.sh &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
L=data/processed/p083/logs
E=data/processed/p083/engine
FILES="$E/e180_rest1172/c0of2 $E/e180_rest1172/c1of2 $E/e180_400/c0of1 $E/mb116/c0of2 $E/mb116/c1of2"
t0=$(date +%s)
while true; do
  ok=1; for f in $FILES; do [ -s $f/p083_engine.pkl ] || ok=0; done
  [ $ok = 1 ] && break
  grep -l Traceback $L/engine_*of*.log 2>/dev/null && { echo "engine FAILED"; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt 21600 ] && { echo "engine timeout"; exit 1; }
  sleep 60
done
echo "[post] engine done $(date)"
CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=4 scripts/run_limited.sh --cores 4 .venv_fwd/bin/python scripts/p083_replay.py --stage cands > $L/cands.log 2>&1 || { echo "cands FAILED"; tail -5 $L/cands.log; exit 1; }
echo "[post] cands done $(date)"; grep "p083 cands" $L/cands.log
g=1; pids=""
for p in e180_rest1172 e180_400 mb116; do
  CUDA_VISIBLE_DEVICES=$g CASMI_MEM_GB=0 scripts/run_limited.sh --cores 6 .venv_fwd/bin/python scripts/p083_replay.py --stage gpu --panel $p > $L/gpu_$p.log 2>&1 & pids="$pids $!"; g=$((g+1))
done
rc=0; for p in $pids; do wait $p || rc=1; done
[ $rc = 0 ] || { echo "gpu FAILED"; exit 1; }
echo "[post] gpu done $(date)"; grep -h "p083 gpu" $L/gpu_*.log
pids=""
for p in e180_rest1172 e180_400 mb116; do
  CUDA_VISIBLE_DEVICES= CASMI_MAX_WORKERS=8 scripts/run_limited.sh --cores 8 .venv_fwd/bin/python scripts/p083_replay.py --stage replay --panel $p > $L/replay_$p.log 2>&1 & pids="$pids $!"
done
rc=0; for p in $pids; do wait $p || rc=1; done
[ $rc = 0 ] || { echo "replay FAILED"; exit 1; }
echo "[post] replay done $(date)"; grep -h "p083 replay" $L/replay_*.log
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p083_score.py > $L/score.log 2>&1 || { echo "score FAILED"; tail -5 $L/score.log; exit 1; }
echo "[post] score done $(date)"

#!/usr/bin/env bash
# PROP-146 段 1-1 の判定: 腕の chain (pid $1) の終わりを待ち、20 本の evidence が揃っていれば score_k --stage s1 を回す
# usage: CASMI_OWNER=PROP-146 nohup scripts/notify_run.sh p146-s1score <log> -- bash scripts/p146/s1score_chain.sh <腕の chain の pid> &
set -euo pipefail
cd "$(dirname "$0")/../.."
P=$1
end=$(( $(date +%s) + 4*3600 ))
while kill -0 "$P" 2>/dev/null; do
  [ "$(date +%s)" -lt "$end" ] || { echo "腕の chain が 4 h で終わらない"; exit 2; }
  sleep 30
done
n=0
for a in NPX5 NPUX5; do for r in r1 r2; do for f in 0 1 2 3 4; do
  [ -f experiments/evidence/p146-s1/fit/R/arms/${a}_${r}_f${f}.json ] && n=$((n+1)) || echo "欠け ${a}_${r}_f${f}"
done; done; done
[ "$n" -eq 20 ] || { echo "腕が $n / 20 本 (判定しない)"; exit 3; }
export PYTHONHASHSEED=0 CASMI_MAX_WORKERS=8 PYTHONPATH=$PWD/src
unset CASMI_P146_PRE_RULE
scripts/run_limited.sh --cores 8 .venv/bin/python scripts/p146/score_k.py --stage s1
echo "P146_S1SCORE_DONE $(date)"

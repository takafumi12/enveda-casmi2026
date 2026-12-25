#!/usr/bin/env bash
# PROP-122 段 1e: e1_J− の chain (p122-e1j) の process が終わるのを待ち (上限 4 h)、j_c1np の特徴 (e1_J− の点つき) と e1j.pkl が
# 今回の chain で書かれていれば、p122_fit --stage run (7 腕 × 8 seed、9 lane + j_c1np) を回す。無ければ失敗で抜ける (J-c1np 未測で回さない)。
# usage: nohup scripts/notify_run.sh p122-s1 data/processed/p122/logs/s1.log -- bash scripts/p122_s1_chain.sh <e1j の notify_run の PID> <起動の epoch 秒> &
set -euo pipefail
cd "$(dirname "$0")/.."
PID=$1; T0=$2
D=$(realpath data)/processed
for k in $(seq 1 480); do kill -0 "$PID" 2>/dev/null || break; sleep 30; done
kill -0 "$PID" 2>/dev/null && { echo "CHAIN_FAILED: e1j の chain が 4 h で終わらない"; exit 1; }
for f in $D/p122/featc/j_c1np.parquet $D/p122/e1j/e1j.pkl; do
  [ -s "$f" ] && [ "$(stat -c %Y "$f")" -gt "$T0" ] || { echo "CHAIN_FAILED: $f が無いか古い (e1j の chain が失敗、data/processed/p122/logs/e1j.log)"; exit 1; }
done
echo "=== $(date '+%F %T') e1j ok → p122_fit run"
CASMI_MAX_WORKERS=16 scripts/run_limited.sh --cores 16 .venv/bin/python scripts/p122_fit.py --stage run
echo "=== $(date '+%F %T') p122-s1 ALL DONE"

#!/usr/bin/env bash
# PROP-032: chain <tag> の終端 (attention) を待ち、DONE なら p032_post_check.py <arms> を回す。
#   nohup scripts/notify_run.sh p032-b2-post data/processed/p032/logs/b2_post.log -- bash scripts/p032_post_after.sh p032-b2g-commit2 b2 &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
TAG=$1; ARMS=$2; A=experiments/state/attention.jsonl; t0=$(date +%s)
until grep -E "\"chain\": ?\"$TAG\"" "$A" | grep -qE '"kind": ?"(DONE|FAILED|GONE)"'; do
  [ $(( $(date +%s) - t0 )) -gt 43200 ] && { echo "12h で $TAG が終わらない"; exit 3; }
  sleep 300
done
last=$(grep -E "\"chain\": ?\"$TAG\"" "$A" | tail -1); echo "$last"
echo "$last" | grep -qE '"kind": ?"DONE"' || { echo "$TAG が DONE でない → 確認は回さない"; exit 2; }
scripts/run_limited.sh --cores 1 .venv/bin/python scripts/p032_post_check.py "$ARMS"

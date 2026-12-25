#!/usr/bin/env bash
# PROP-032: p032-a1-commit4・p032-b1-commit3・p032-B0-lb2 の終端 (attention) を待ってから p032_post_check.py を回す。
#   nohup scripts/notify_run.sh p032-post data/processed/p032/logs/post.log -- bash scripts/p032_post_chain.sh &
# どれかが FAILED/GONE なら、その時点で exit 2 (確認は回さない)。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
A=experiments/state/attention.jsonl
t0=$(date +%s)
term() { grep -E "\"chain\": ?\"$1\"" "$A" | grep -oE '"kind": ?"(DONE|FAILED|GONE)"' | tail -1 | grep -oE 'DONE|FAILED|GONE'; }
while true; do
  s1=$(term p032-a1-commit4); s2=$(term p032-b1-commit3); s3=$(term p032-B0-lb2)
  echo "$(date +%H:%M:%S) a1=${s1:-待ち} b1=${s2:-待ち} B0=${s3:-待ち}"
  for s in "$s1" "$s2" "$s3"; do case "$s" in FAILED|GONE) echo "終端が $s → 確認は回さない"; exit 2;; esac; done
  [ "$s1" = DONE ] && [ "$s2" = DONE ] && [ "$s3" = DONE ] && break
  [ $(( $(date +%s) - t0 )) -gt $(( 30 * 3600 )) ] && { echo "30h で揃わない"; exit 3; }
  sleep 300
done
.venv/bin/python scripts/p032_post_check.py

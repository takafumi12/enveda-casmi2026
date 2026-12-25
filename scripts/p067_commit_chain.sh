#!/usr/bin/env bash
# PROP-067: commit 待ち (7 つの HEALTH_OK) → 通ったら LB 待ちを続けて起動 (p070_commit_chain.sh の写し + commit OK で attention に ALERT「提出してよい」 — READY は起こしが拾わない)。
#   nohup scripts/notify_run.sh p067-commit data/processed/p067/logs/commit_chain.log -- bash scripts/p067_commit_chain.sh '<v1 の lastRunTime>' &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
echo "[p067 chain] commit 待ち開始 $(date '+%F %T')"
bash scripts/p067_wait_src.sh "$1"; rc=$?
[ $rc -eq 0 ] || { echo "[p067 chain] commit 待ちが失敗 rc=$rc → LB 待ちは起動しない"; exit $rc; }
echo "[p067 chain] commit OK → LB 待ち開始 $(date '+%F %T')"
python3 scripts/attention.py add --chain p067-commit --kind ALERT --detail "提出してよい: kanekotakafumi/casmi26-p067-src の Web の GPU 版 (commit で 7 つの HEALTH_OK)、説明文 'PROP-067 attack glacier-ft'"
bash scripts/p067_lb_wait.sh; rc=$?
echo "[p067 chain] LB 待ち終了 rc=$rc $(date '+%F %T')"
exit $rc

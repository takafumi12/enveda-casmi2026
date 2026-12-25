#!/usr/bin/env bash
# PROP-070: commit 待ち (7 つの HEALTH_OK) → 通ったら LB 待ちを続けて起動 (068 で「つながる」と誤報した反省から、1 本の chain で順に回す)。
#   nohup scripts/notify_run.sh p070-commit data/processed/p070/logs/commit_chain.log -- bash scripts/p070_commit_chain.sh '<v1 の lastRunTime>' &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
echo "[p070 chain] commit 待ち開始 $(date '+%F %T')"
bash scripts/p070_wait_src.sh "$1"; rc=$?
[ $rc -eq 0 ] || { echo "[p070 chain] commit 待ちが失敗 rc=$rc → LB 待ちは起動しない"; exit $rc; }
echo "[p070 chain] commit OK → LB 待ち開始 $(date '+%F %T')"
bash scripts/p070_lb_wait.sh; rc=$?
echo "[p070 chain] LB 待ち終了 rc=$rc $(date '+%F %T')"
exit $rc

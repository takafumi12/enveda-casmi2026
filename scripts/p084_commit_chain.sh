#!/usr/bin/env bash
# PROP-084: commit 待ち (8 つの HEALTH_OK + BIO_OK + [p084] PCL_OK) → 通ったら attention に ALERT「提出してよい」を書き → LB 待ち (1 本の chain、PROP-070 の落とし穴の型)。
#   nohup scripts/notify_run.sh p084-commit data/processed/p084/logs/commit_chain.log -- bash scripts/p084_commit_chain.sh '<v1 の lastRunTime>' &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
echo "[p084 chain] commit 待ち開始 $(date '+%F %T')"
bash scripts/p084_wait_src.sh "$1"; rc=$?
[ $rc -eq 0 ] || { echo "[p084 chain] commit 待ちが失敗 rc=$rc → LB 待ちは起動しない"; exit $rc; }
lr=$(scripts/kg.sh kernels list --mine --sort-by dateRun --page-size 50 --csv 2>/dev/null | awk -F, '$1=="kanekotakafumi/casmi26-p084-src"{print $4}' | head -1)
python3 scripts/attention.py add --chain p084-commit --kind ALERT \
  --detail "提出してよい: kanekotakafumi/casmi26-p084-src (lastRunTime ${lr:-?} の GPU 版)、説明文 'PROP-084 attack pubchemlite'。線 C: LB ≥ 0.453 で採用 (submission-p084-rule)" || true
echo "[p084 chain] commit OK → ALERT を書いた → LB 待ち開始 $(date '+%F %T')"
bash scripts/p084_lb_wait.sh; rc=$?
echo "[p084 chain] LB 待ち終了 rc=$rc $(date '+%F %T')"
exit $rc

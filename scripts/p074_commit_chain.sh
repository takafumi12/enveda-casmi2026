#!/usr/bin/env bash
# PROP-074: commit 待ち (9 つの HEALTH_OK + BIO_OK) → 通ったら attention に ALERT「提出してよい」を書き → LB 待ち (1 本の chain、PROP-070 の落とし穴の型)。
#   nohup scripts/notify_run.sh p074-commit data/processed/p074/logs/commit_chain.log -- bash scripts/p074_commit_chain.sh '<v1 の lastRunTime>' &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
echo "[p074 chain] commit 待ち開始 $(date '+%F %T')"
bash scripts/p074_wait_src.sh "$1"; rc=$?
[ $rc -eq 0 ] || { echo "[p074 chain] commit 待ちが失敗 rc=$rc → LB 待ちは起動しない"; exit $rc; }
lr=$(scripts/kg.sh kernels list --mine --sort-by dateRun --page-size 50 --csv 2>/dev/null | awk -F, '$1=="kanekotakafumi/casmi26-p074-src"{print $4}' | head -1)
python3 scripts/attention.py add --chain p074-commit --kind ALERT \
  --detail "提出してよい: kanekotakafumi/casmi26-p074-src (lastRunTime ${lr:-?} の GPU 版)、説明文 'PROP-074 attack e2-depth7'。線 C′: LB ≥ 0.453 で採用 (合格は効き目の証拠ではない)" || true
echo "[p074 chain] commit OK → ALERT を書いた → LB 待ち開始 $(date '+%F %T')"
bash scripts/p074_lb_wait.sh; rc=$?
echo "[p074 chain] LB 待ち終了 rc=$rc $(date '+%F %T')"
exit $rc

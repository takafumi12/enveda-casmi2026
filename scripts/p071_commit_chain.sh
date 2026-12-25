#!/usr/bin/env bash
# PROP-071: commit 待ち (8 つの HEALTH_OK + BIO_OK) → 通ったら attention に ALERT「提出してよい」を書き → LB 待ち (1 本の chain、PROP-070 の落とし穴の型)。
#   nohup scripts/notify_run.sh p071-commit data/processed/p071/logs/commit_chain.log -- bash scripts/p071_commit_chain.sh '<v1 の lastRunTime>' &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
echo "[p071 chain] commit 待ち開始 $(date '+%F %T')"
bash scripts/p071_wait_src.sh "$1"; rc=$?
[ $rc -eq 0 ] || { echo "[p071 chain] commit 待ちが失敗 rc=$rc → LB 待ちは起動しない"; exit $rc; }
lr=$(scripts/kg.sh kernels list --mine --sort-by dateRun --page-size 50 --csv 2>/dev/null | awk -F, '$1=="kanekotakafumi/casmi26-p071-src"{print $4}' | head -1)
python3 scripts/attention.py add --chain p071-commit --kind ALERT \
  --detail "提出してよい: kanekotakafumi/casmi26-p071-src (lastRunTime ${lr:-?} の GPU 版)、説明文 'PROP-071 attack chebi-cc-by'。線 C′: LB ≥ 0.448 で採用" || true
echo "[p071 chain] commit OK → ALERT を書いた → LB 待ち開始 $(date '+%F %T')"
bash scripts/p071_lb_wait.sh; rc=$?
echo "[p071 chain] LB 待ち終了 rc=$rc $(date '+%F %T')"
exit $rc

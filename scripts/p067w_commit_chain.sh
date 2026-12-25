#!/usr/bin/env bash
# PROP-067 §6.9 配線の確認: commit 待ち (7 つの HEALTH_OK + 被覆率 ≥ 0.95) → 通ったら attention に ALERT「提出してよい」→ LB 待ち (1 本の chain)。
#   nohup scripts/notify_run.sh p067w-commit data/processed/p067/logs/p067w_chain.log -- bash scripts/p067w_commit_chain.sh '<v1 の lastRunTime>' &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
echo "[p067w chain] commit 待ち開始 $(date '+%F %T')"
bash scripts/p067w_wait_src.sh "$1"; rc=$?
[ $rc -eq 0 ] || { echo "[p067w chain] commit 待ちが失敗 rc=$rc → LB 待ちは起動しない (commit で被覆率が落ちたなら規則 a)"; exit $rc; }
lr=$(scripts/kg.sh kernels list --mine --sort-by dateRun --page-size 50 --csv 2>/dev/null | awk -F, '$1=="kanekotakafumi/casmi26-p067w-src"{print $4}' | head -1)
python3 scripts/attention.py add --chain p067w-commit --kind ALERT \
  --detail "提出してよい: kanekotakafumi/casmi26-p067w-src (lastRunTime ${lr:-?} の GPU 版)、説明文 'PROP-067 wiring check'。規則 submission-p067-wire-rule: ERROR → a / LB 0.425±0.001 → b / それ以外 → c" || true
echo "[p067w chain] commit OK → ALERT を書いた → LB 待ち開始 $(date '+%F %T')"
bash scripts/p067w_lb_wait.sh; rc=$?
echo "[p067w chain] LB 待ち終了 rc=$rc $(date '+%F %T')"
exit $rc

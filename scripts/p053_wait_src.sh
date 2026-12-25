#!/usr/bin/env bash
# PROP-053: casmi26-p053-atk-src の Web の GPU 版 (v2 以降) の終端を待ち、log の完了の印 ([p053] HEALTH_OK ほか) を確かめる。
#   nohup scripts/notify_run.sh p053-atk-commit data/processed/p053/logs/atk_commit.log -- bash scripts/p053_wait_src.sh atk &
# 待ちは scripts/p032_wait_src.sh (lastRunTime が v1 より後の版 → p031_wait_kernel.sh、GPU ガードで止まった CPU 版は飛ばす)。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
case "${1:-}" in
  atk)  KID=kanekotakafumi/casmi26-p053-atk-src;  AFTER='2026-10-13 01:14:10.890000'; MARKS='\[p053\] HEALTH_OK;\[casmi\] HEALTH_OK'; DESC='PROP-053 attack WR1';;
  *) echo "usage: $0 atk"; exit 2;;
esac
EV=experiments/evidence/p053-$1-commit
mkdir -p "$EV"
P031_HEALTH_MARKS="$MARKS" bash scripts/p032_wait_src.sh "$KID" "$EV" "$AFTER" || exit $?
[ -s "$EV/kernel_log.txt" ] && grep -oE "\[p053\] HEALTH[^\"]{0,400}" "$EV/kernel_log.txt" | head -2
echo "提出してよい (説明文: $DESC)"

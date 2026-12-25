#!/usr/bin/env bash
# PROP-049: casmi26-p049-{atk,cons}-src の Web の GPU 版 (v2 以降) の終端を待ち、log の完了の印 ([p049] HEALTH_OK ほか) を確かめる。
#   nohup scripts/notify_run.sh p049-<atk|cons>-commit data/processed/p049/logs/<atk|cons>_commit.log -- bash scripts/p049_wait_src.sh <atk|cons> &
# 待ちは scripts/p032_wait_src.sh (lastRunTime が v1 より後の版 → p031_wait_kernel.sh、GPU ガードで止まった CPU 版は飛ばす)。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
case "${1:-}" in
  atk)  KID=kanekotakafumi/casmi26-p049-atk-src;  AFTER='2026-10-12 12:36:22.597000'; MARKS='\[p049\] HEALTH_OK;\[casmi\] HEALTH_OK'; DESC='PROP-049 attack A-pos';;
  cons) KID=kanekotakafumi/casmi26-p049-cons-src; AFTER='2026-10-12 12:36:25.477000'; MARKS='\[p049\] HEALTH_OK'; DESC='PROP-049 cons A-pos';;
  *) echo "usage: $0 atk|cons"; exit 2;;
esac
EV=experiments/evidence/p049-$1-commit
mkdir -p "$EV"
P031_HEALTH_MARKS="$MARKS" bash scripts/p032_wait_src.sh "$KID" "$EV" "$AFTER" || exit $?
[ -s "$EV/kernel_log.txt" ] && grep -oE "\[p049\] HEALTH[^\"]{0,400}" "$EV/kernel_log.txt" | head -2
echo "提出してよい (説明文: $DESC)"

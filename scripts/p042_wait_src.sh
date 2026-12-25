#!/usr/bin/env bash
# PROP-042: casmi26-p042-src の Web の GPU 版 (v2 以降) の終端を待ち、log で [casmi] HEALTH_OK と [p042] HEALTH_OK を確かめる。
#   nohup scripts/notify_run.sh p042-commit data/processed/p042/logs/commit_wait.log -- bash scripts/p042_wait_src.sh &
# 待ちは scripts/p032_wait_src.sh (新しい版の出現 → p031_wait_kernel.sh で終端、GPU ガードで止まった CPU 版は飛ばす)。
# COMPLETE でも log が取れない (429) ときは casmi_health.json・p042_health.json の有無で代わりに確かめ、どちらも無ければ失敗 (exit 5)。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
KID=kanekotakafumi/casmi26-p042-src; EV=experiments/evidence/p042-commit
AFTER='2026-10-11 02:36:43.863000'      # v1 (API で置いた CPU 版) の lastRunTime
mkdir -p $EV
bash scripts/p032_wait_src.sh "$KID" "$EV" "$AFTER" || exit $?
L=$EV/kernel_log.txt
ok1=0; ok2=0
if [ -s "$L" ]; then
  grep -q "\[casmi\] HEALTH_OK" "$L" && ok1=1
  grep -q "\[p042\] HEALTH_OK" "$L" && ok2=1
  grep -oE "\[p042\] HEALTH[^\"]{0,300}" "$L" | head -2
else
  [ -s "$EV/casmi_health.json" ] && ok1=1
  [ -s "$EV/p042_health.json" ] && ok2=1
fi
echo "casmi HEALTH_OK=$ok1 p042 HEALTH_OK=$ok2"
[ $ok1 -eq 1 ] && [ $ok2 -eq 1 ] || exit 5
echo "提出してよい (説明文: PROP-042 A+p4+q1q2 r1)"

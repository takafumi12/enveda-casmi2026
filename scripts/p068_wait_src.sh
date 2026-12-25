#!/usr/bin/env bash
# PROP-068: casmi26-p068-src の Web の GPU 版 (v2 以降) の終端を待ち、log で [casmi]・[p042]・[p059]・[p060]・[p062]・[p068] HEALTH_OK を確かめる (p064_wait_src.sh の写し)。
#   nohup scripts/notify_run.sh p068-commit data/processed/p068/logs/commit_wait.log -- bash scripts/p068_wait_src.sh &
# log が取れない (429) ときは health の json 3 個だけを 1 ページで取り直し、それでも無ければ失敗 (exit 5)。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
KID=kanekotakafumi/casmi26-p068-src; EV=experiments/evidence/p068-commit
AFTER='2026-10-15 01:12:21.623000'      # v1 (API で置いた CPU 版、ガードで停止) の lastRunTime
mkdir -p $EV
bash scripts/p032_wait_src.sh "$KID" "$EV" "$AFTER" || exit $?
L=$EV/kernel_log.txt
if [ ! -s "$L" ] || [ ! -s "$EV/p068_health.json" ]; then
  sleep 300
  scripts/kg.sh kernels output "$KID" -p "$EV" --page-size 200 \
    --file-pattern '^(p068_health\.json|p062_health\.json|p060_health\.json|p059_health\.json|p042_health\.json|casmi_health\.json|run_manifest\.json)$' || true
fi
ok1=0; ok2=0; ok3=0; ok4=0; ok5=0; ok6=0
if [ -s "$L" ]; then
  grep -q "\[casmi\] HEALTH_OK" "$L" && ok1=1
  grep -q "\[p042\] HEALTH_OK" "$L" && ok2=1
  grep -q "\[p059\] HEALTH_OK" "$L" && ok3=1
  grep -q "\[p060\] HEALTH_OK" "$L" && ok4=1
  grep -q "\[p062\] HEALTH_OK" "$L" && ok5=1
  grep -q "\[p068\] HEALTH_OK" "$L" && ok6=1
  grep -oE "\[p06[028]\] HEALTH[^\"]{0,400}" "$L" | head -4
else
  [ -s "$EV/casmi_health.json" ] && ok1=1
  [ -s "$EV/p042_health.json" ] && ok2=1
  [ -s "$EV/p059_health.json" ] && ok3=1
  [ -s "$EV/p060_health.json" ] && ok4=1
  [ -s "$EV/p062_health.json" ] && ok5=1
  [ -s "$EV/p068_health.json" ] && ok6=1
fi
echo "casmi HEALTH_OK=$ok1 p042 HEALTH_OK=$ok2 p059 HEALTH_OK=$ok3 p060 HEALTH_OK=$ok4 p062 HEALTH_OK=$ok5 p068 HEALTH_OK=$ok6"
[ $ok1 -eq 1 ] && [ $ok2 -eq 1 ] && [ $ok3 -eq 1 ] && [ $ok4 -eq 1 ] && [ $ok5 -eq 1 ] && [ $ok6 -eq 1 ] || exit 5
echo "提出してよい (説明文: PROP-068 attack rank2)"

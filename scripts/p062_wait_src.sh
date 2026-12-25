#!/usr/bin/env bash
# PROP-062: casmi26-p062-src の Web の GPU 版 (v2 以降) の終端を待ち、log で [casmi]・[p042]・[p059]・[p062] HEALTH_OK を確かめる (p059_wait_src.sh の写し)。
#   nohup scripts/notify_run.sh p062-commit data/processed/p062/logs/commit_wait.log -- bash scripts/p062_wait_src.sh &
# log が取れない (429) ときは health の json 4 個だけを 1 ページで取り直し、それでも無ければ失敗 (exit 5)。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
KID=kanekotakafumi/casmi26-p062-src; EV=experiments/evidence/p062-commit
AFTER='2026-10-14 03:27:15.050000'      # v1 (API で置いた CPU 版) の lastRunTime
mkdir -p $EV
bash scripts/p032_wait_src.sh "$KID" "$EV" "$AFTER" || exit $?
L=$EV/kernel_log.txt
if [ ! -s "$L" ] || [ ! -s "$EV/p062_health.json" ]; then
  sleep 300
  scripts/kg.sh kernels output "$KID" -p "$EV" --page-size 200 \
    --file-pattern '^(p062_health\.json|p059_health\.json|p042_health\.json|casmi_health\.json|run_manifest\.json)$' || true
fi
ok1=0; ok2=0; ok3=0; ok4=0
if [ -s "$L" ]; then
  grep -q "\[casmi\] HEALTH_OK" "$L" && ok1=1
  grep -q "\[p042\] HEALTH_OK" "$L" && ok2=1
  grep -q "\[p059\] HEALTH_OK" "$L" && ok3=1
  grep -q "\[p062\] HEALTH_OK" "$L" && ok4=1
  grep -oE "\[p062\] (XF|HEALTH)[^\"]{0,400}" "$L" | head -2
else
  [ -s "$EV/casmi_health.json" ] && ok1=1
  [ -s "$EV/p042_health.json" ] && ok2=1
  [ -s "$EV/p059_health.json" ] && ok3=1
  [ -s "$EV/p062_health.json" ] && ok4=1
fi
echo "casmi HEALTH_OK=$ok1 p042 HEALTH_OK=$ok2 p059 HEALTH_OK=$ok3 p062 HEALTH_OK=$ok4"
[ $ok1 -eq 1 ] && [ $ok2 -eq 1 ] && [ $ok3 -eq 1 ] && [ $ok4 -eq 1 ] || exit 5
echo "提出してよい (説明文: PROP-062 attack GL cross-formula top1)"

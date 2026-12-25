#!/usr/bin/env bash
# PROP-121 p121-web-check の前段: ユーザーが Web で GPU T4 の Save & Run All をした casmi26-p121-src の版の終端を待ち、出力を取る。
#   CASMI_OWNER=PROP-121 nohup scripts/notify_run.sh p121-web data/processed/p121/logs/web.log -- bash scripts/p121_wait_web.sh &
# status を 15 分間隔で見る (API は他の LB 待ちと共有、429 を避ける)。10 h で諦める。COMPLETE で出力を data/processed/p121/web/ に取る
# (A の表・submission はコンペデータ由来なので git 外)。照合は scripts/p121_webcheck.py。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
KID=kanekotakafumi/casmi26-p121-src
OUT=$(readlink -f data)/processed/p121/web
mkdir -p "$OUT"
t0=$(date +%s)
while true; do
  st=$(scripts/kg.sh kernels status "$KID" 2>&1 | tail -1)
  echo "$(date -u +%H:%M:%S) $st"
  case "$st" in
    *COMPLETE*|*complete*) RES=complete; break;;
    *ERROR*|*error*|*CANCEL*|*cancel*) RES=error; break;;
  esac
  [ $(( $(date +%s) - t0 )) -gt $(( 10 * 3600 )) ] && { RES=timeout; break; }
  sleep 900
done
echo "status $RES $(date -u) elapsed_min=$(( ($(date +%s) - t0) / 60 ))"
scripts/kg.sh kernels list --mine --sort-by dateRun --page-size 5 --csv 2>/dev/null | grep "$KID" | tee "$OUT/kernel_list.csv"
[ -d "$OUT/kroot" ] && mv -f "$OUT/kroot" "$OUT/stale_$(date +%s)"
mkdir -p "$OUT/kroot"
for i in 1 2 3; do
  scripts/kg.sh kernels output "$KID" -p "$OUT/kroot" --page-size 200 \
    --file-pattern '(\.log|submission\.csv|run_manifest\.json|_health\.json|pc_lists(_v5)?\.json|eng_lists(_v5)?\.json|p086_agree(_v5)?\.json|p121/.*|p121_tp/(meta\.json|child\.log|cfg\.json|mol\.jsonl|A\.parquet)|(gl_out|ice_out)\.json\.meta\.json|p102p_.*\.json)$' && break
  sleep 300
done
L=$(ls "$OUT"/kroot/*.log 2>/dev/null | head -1)
[ -n "$L" ] && python3 -c "
import json,sys
L=json.load(open('$L')); open('$OUT/kernel_log.txt','w').write(''.join(x.get('data','') for x in L))" || echo "log を取れない"
find "$OUT/kroot" -type f | sed "s|$OUT/kroot/||" | sort | head -80
[ "$RES" = complete ] || exit 5
echo P121_WEB_DONE

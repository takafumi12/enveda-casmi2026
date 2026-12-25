#!/usr/bin/env bash
# PROP-031: Web (Save Version / Save & Run All) で走らせた kernel の終端を待ち、log・小さい出力を取る (push はしない)。
#   nohup scripts/notify_run.sh <tag> <log> -- bash scripts/p031_wait_kernel.sh <owner/slug> <evidence dir> &
# API から push した GPU kernel は週 6 h の別枠で、超えると push 後 3 分で ERROR になる (2026-10-07)。Web の実行は 30 h 枠で動く。
# 完了判定 = status COMPLETE (健全性のセルが末尾で assert する → COMPLETE = assert 通過)。429 で出力が取れなくても COMPLETE なら成功扱い。
set -uo pipefail
cd "$(dirname "$0")/.."
KID=$1; EV=$2
mkdir -p "$EV"
t0=$(date +%s)
while true; do
  st=$(scripts/kg.sh kernels status "$KID" 2>&1 | tail -1)
  echo "$(date +%H:%M:%S) $st"
  case "$st" in
    *COMPLETE*|*complete*) RES=complete; break;;
    *ERROR*|*error*|*CANCEL*|*cancel*) RES=error; break;;
  esac
  [ $(( $(date +%s) - t0 )) -gt $(( 10 * 3600 )) ] && { RES=timeout; break; }
  sleep 900   # API は PROP-029 の LB 待ちと共有 (429 を避けて 15 分間隔)
done
echo "status $RES $(date) elapsed_min=$(( ($(date +%s) - t0) / 60 ))"
# 前の版の log を残したまま取得が 429 で失敗すると、古い log をこの版の log として読んでしまう (2026-10-13 PROP-059:
# GPU ガードで止まった CPU 版の log を COMPLETE の GPU 版の log と読み、ガード版と誤判定)。取得の前に退避する
mkdir -p "$EV/stale_logs"
for f in "$EV"/*.log "$EV/kernel_log.txt"; do [ -e "$f" ] && mv -f "$f" "$EV/stale_logs/$(date +%s)_$(basename "$f")"; done
for i in 1 2 3; do
  scripts/kg.sh kernels output "$KID" -p "$EV" --file-pattern '(\.log|submission\.csv|run_manifest\.json|casmi_health\.json|cfg\.json|ice_out\.json\.meta\.json|gl_out\.json\.meta\.json)$' && break
  sleep 300
done
L=$(ls "$EV"/*.log 2>/dev/null | head -1)
[ -n "$L" ] && python3 -c "
import json
L=json.load(open('$L')); open('$EV/kernel_log.txt','w').write(''.join(x.get('data','') for x in L))"
[ "$RES" = complete ] || exit 5
if [ -s "$EV/casmi_health.json" ]; then
  python3 -c "import json;h=json.load(open('$EV/casmi_health.json'));print('health', {k:h.get(k) for k in ('scene','n_mol','secs','n_errors','eng_nonempty','pc_lists','base_nonempty','join_mol','ice_scored_den','ice_den','gl_scored_den','sub_rows','sub_with_stereo')})"
else
  echo "casmi_health.json が取れない (429 等)。COMPLETE = 末尾セルの assert 通過として扱う"
fi
# 完了の印: 既定は HEALTH_OK。印を出さない NB (PROP-035 の自前系統) は P031_HEALTH_MARKS に「; 区切りの正規表現 (全部必須)」を渡す
IFS=';' read -ra _marks <<< "${P031_HEALTH_MARKS:-HEALTH_OK}"
for _m in "${_marks[@]}"; do
  [ -s "$EV/kernel_log.txt" ] && ! grep -qE "$_m" "$EV/kernel_log.txt" && { echo "log はあるが完了の印 '$_m' が無い"; exit 6; }
done
echo P031_WAIT_DONE

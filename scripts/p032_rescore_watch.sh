#!/usr/bin/env bash
# PROP-032: host の再採点 (topic 746954、hidden test の m/z を電子 1 個分修正) で、既存の提出の publicScore が変わるのを待つ。
#   nohup scripts/notify_run.sh p032-rescore data/processed/p032/logs/rescore.log -- bash scripts/p032_rescore_watch.sh &
# 起動時の submissions を基準に保存し、2 時間ごとに取り直す。COMPLETE の提出で publicScore が 1 本でも変わったら
# 差の表を experiments/evidence/p032-rescore/diff_<時刻>.csv に書いて exit 0 (attention に DONE)。96 h で変化が無ければ exit 3。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
OUT=experiments/evidence/p032-rescore; mkdir -p "$OUT"
get() { scripts/kg.sh competitions submissions -c enveda-CASMI26-molecule-id-mass-spectra --csv 2>/dev/null | tr -d '\r'; }
base=$(get); [ -n "$base" ] || { echo "基準の取得に失敗"; exit 4; }
printf '%s\n' "$base" > "$OUT/base_$(date +%Y%m%d_%H%M).csv"
t0=$(date +%s)
while true; do
  sleep 7200
  now=$(get); [ -n "$now" ] || { echo "$(date +%H:%M) 取得失敗"; continue; }
  d=$(python3 - "$base" "$now" <<'PY'
import sys, csv, io
rd = lambda s: {r['ref']: r for r in csv.DictReader(io.StringIO(s)) if 'COMPLETE' in r['status']}
a, b = rd(sys.argv[1]), rd(sys.argv[2])
rows = [f"{k},{a[k]['date']},{a[k]['description']},{a[k]['publicScore']},{b[k]['publicScore']}" for k in a if k in b and a[k]['publicScore'] != b[k]['publicScore']]
print('\n'.join(rows))
PY
)
  echo "$(date +%m-%d %H:%M) 変化 $(printf '%s' "$d" | grep -c .) 本"
  if [ -n "$d" ]; then
    f="$OUT/diff_$(date +%Y%m%d_%H%M).csv"; { echo "ref,date,description,old,new"; printf '%s\n' "$d"; } > "$f"
    printf '%s\n' "$now" > "$OUT/now_$(date +%Y%m%d_%H%M).csv"; cat "$f"; exit 0
  fi
  [ $(( $(date +%s) - t0 )) -gt $(( 96 * 3600 )) ] && { echo "96h で変化なし"; exit 3; }
done

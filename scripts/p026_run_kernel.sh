#!/usr/bin/env bash
# PROP-026 段 2: 複製 NB を Kaggle に push し、commit の完了まで待って log・小さい出力を取る (司令承認 2026-10-06)。
#   nohup scripts/notify_run.sh p026-<mode> <log> -- bash scripts/p026_run_kernel.sh <fullsmoke|submit> <evidence dir> &
# 完了判定 = kernels status の終端 (complete / error / cancel)。成功扱いは complete かつ log に HEALTH_OK があるときだけ。
set -uo pipefail
cd "$(dirname "$0")/.."
MODE=$1; EV=$2
PUSH=${PUSH_DIR:-data/processed/kaggle_push/casmi26-p026-b420-$MODE}   # PROP-029 以降は PUSH_DIR で push 先を渡す
KID=$(python3 -c "import json;print(json.load(open('$PUSH/kernel-metadata.json'))['id'])")
mkdir -p "$EV"
# Dataset 2 個が ready であること
for ds in casmi26-p026-pctier casmi26-p026-b420-assets; do
  st=$(scripts/kg.sh datasets status kanekotakafumi/$ds 2>&1 | tail -1)
  echo "dataset $ds: $st"
  echo "$st" | grep -qi ready || { echo "Dataset が ready でない: $ds"; exit 3; }
done
echo "push $KID $(date)"
scripts/kg.sh kernels push -p "$PUSH" || exit 4
sleep 180   # 直後の status は前の版の終端を返すことがある
t0=$(date +%s)
while true; do
  st=$(scripts/kg.sh kernels status "$KID" 2>&1 | tail -1)
  echo "$(date +%H:%M:%S) $st"
  case "$st" in
    *COMPLETE*|*complete*) RES=complete; break;;
    *ERROR*|*error*|*CANCEL*|*cancel*) RES=error; break;;
  esac
  [ $(( $(date +%s) - t0 )) -gt $(( 10 * 3600 )) ] && { RES=timeout; break; }
  sleep 300
done
echo "status $RES $(date) elapsed_min=$(( ($(date +%s) - t0) / 60 ))"
for i in 1 2 3; do
  scripts/kg.sh kernels output "$KID" -p "$EV" --file-pattern '(\.log|submission\.csv|run_manifest\.json|casmi_health\.json|ice_out\.json\.meta\.json|gl_out\.json\.meta\.json)$' && break
  sleep 120
done
L=$(ls "$EV"/*.log 2>/dev/null | head -1)
[ -n "$L" ] && python3 -c "
import json,sys
L=json.load(open('$L')); open('$EV/kernel_log.txt','w').write(''.join(x.get('data','') for x in L))"
[ "$RES" = complete ] || exit 5
# 健全性のセルは NB の末尾で assert する → COMPLETE = assert 通過。log が 429 で取れないときは casmi_health.json の有無で代替する (PROP-029)
if [ -s "$EV/kernel_log.txt" ]; then
  grep -q "HEALTH_OK" "$EV/kernel_log.txt" || { echo "HEALTH_OK が log に無い"; exit 6; }
else
  [ -s "$EV/casmi_health.json" ] || { echo "log も casmi_health.json も取れない (COMPLETE だが健全性の記録なし)"; exit 7; }
  echo "log は取れず (429 等)。COMPLETE = 末尾セルの assert 通過、casmi_health.json あり"
fi
echo P026_KERNEL_DONE

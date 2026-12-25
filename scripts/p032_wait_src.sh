#!/usr/bin/env bash
# PROP-032: <slug>-src (API で CPU のみで置いた kernel) を、ユーザーが Web で Edit → GPU T4 → Save Version した新しい版の終端を待つ。
#   nohup scripts/notify_run.sh <tag> <log> -- bash scripts/p032_wait_src.sh <owner/slug> <evidence dir> <この時刻より後の run を待つ (UTC, 'YYYY-MM-DD HH:MM:SS[.fff]')> &
# 新しい版の出現 = kernels list の lastRunTime が <after> より後。15 分間隔、24 h で諦める (exit 3)。その後は p031_wait_kernel.sh で終端を待つ。
# <after> には CPU の v1 の lastRunTime そのもの (kernels list の値、小数秒まで) を渡す。push の時刻を渡すと v1 の起動がそれより後になり誤発火する (PROP-033 / PROP-032 b2g、2026-10-09)。
# 拾った版が GPU ガードで止まった CPU 版 (log に nvidia-smi の FileNotFoundError か '[p032] GPU が無い') なら、失敗にせずその lastRunTime を新しい <after> にして待ち直す。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
KID=$1; EV=$2; AFTER=$3
t0=$(date +%s)
while true; do
  while true; do
    lr=$(scripts/kg.sh kernels list --mine --sort-by dateRun --page-size 50 --csv 2>/dev/null | awk -F, -v k="$KID" '$1==k{print $4}' | head -1)
    echo "$(date +%H:%M:%S) $KID lastRunTime=${lr:-(取得失敗)} (待つ: > $AFTER)"
    [ -n "$lr" ] && [[ "$lr" > "$AFTER" ]] && break
    [ $(( $(date +%s) - t0 )) -gt $(( 24 * 3600 )) ] && { echo "24h で新しい版が走らない"; exit 3; }
    sleep 900
  done
  bash scripts/p031_wait_kernel.sh "$KID" "$EV"; rc=$?
  L="$EV/kernel_log.txt"
  # ガード版とみなすのは ERROR (rc 5) のときだけ。COMPLETE (rc 0 / 6) をガード版と読まない (2026-10-13 PROP-059)
  if [ "$rc" -eq 5 ] && [ -s "$L" ] && grep -qE "FileNotFoundError.*nvidia-smi|\[p032\] GPU が無い" "$L"; then
    echo "拾った版 ($lr) は GPU ガードで止まった CPU 版 → 失敗にせず、次の版を待つ"
    mv -f "$L" "$EV/kernel_log_cpu_guard_${lr//[^0-9]/}.txt"
    AFTER=$lr
    continue
  fi
  [ "$rc" -ne 0 ] && exit $rc
  break
done
[ -s "$L" ] && grep -oE "\[p032\] (a1 check|b1 identity control|b1 HEALTH|b2 check)[^\"]*" "$L" | tail -3
exit 0

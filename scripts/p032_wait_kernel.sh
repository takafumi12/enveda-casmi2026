#!/usr/bin/env bash
# PROP-032: ユーザーが Web で作る kernel (フォーク等、slug が事前に決まらない) の出現を待ってから、p031_wait_kernel.sh で終端を待つ。
#   nohup scripts/notify_run.sh <tag> <log> -- bash scripts/p032_wait_kernel.sh <slug の正規表現> <evidence dir> [除外する slug] &
#   例: bash scripts/p032_wait_kernel.sh 'p032-a1' experiments/evidence/p032-a1/commit kanekotakafumi/casmi26-p032-a1-src
# 出現 = `kernels list --mine` に正規表現に合う slug (除外 slug 以外) が現れること。15 分間隔、24 h で諦める (exit 3)。
# 現れた kernel が終端 (COMPLETE/ERROR) になるまでは p031_wait_kernel.sh が待つ (Web の Save & Run All 直後は RUNNING)。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PAT=$1; EV=$2; EXCL=${3:-__none__}
t0=$(date +%s)
while true; do
  KID=$(scripts/kg.sh kernels list --mine --sort-by dateCreated --page-size 50 --csv 2>/dev/null | awk -F, 'NR>1{print $1}' \
        | grep -E -- "$PAT" | grep -vxF -- "$EXCL" | head -1)
  echo "$(date +%H:%M:%S) match=${KID:-(なし)}"
  [ -n "$KID" ] && break
  [ $(( $(date +%s) - t0 )) -gt $(( 24 * 3600 )) ] && { echo "24h で kernel が現れない"; exit 3; }
  sleep 900
done
echo "kernel $KID"
bash scripts/p031_wait_kernel.sh "$KID" "$EV" || exit $?
L="$EV/kernel_log.txt"
[ -s "$L" ] && grep -oE "\[p032\] (a1 check|b1 identity control|b1 HEALTH)[^\"]*" "$L" | tail -3
exit 0

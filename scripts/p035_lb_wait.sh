#!/usr/bin/env bash
# PROP-035 (p032_lb_wait.sh の写し、出力先だけ p035-s1-lb に): ユーザーの提出を待って LB を取る。説明文に <desc> を含み、ref が <after_ref> より新しい提出を 15 分間隔で探し、
# COMPLETE になったら experiments/evidence/p035-s1-lb/<tag>/lb_<ref>.csv に書いて exit 0 (attention に DONE)。
#   nohup scripts/notify_run.sh p035-<tag>-lb data/processed/p035/logs/<tag>_lb.log -- bash scripts/p035_lb_wait.sh <tag> "<desc>" <after_ref> &
# 判定 (§3 の w・c) は記録してから手で当てる (ledger は scripts/exp.py log 経由)。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
TAG=$1; DESC=$2; AFTER=$3
OUTD=experiments/evidence/p035-s1-lb/$TAG; mkdir -p "$OUTD"
t0=$(date +%s)
while true; do
  rows=$(scripts/kg.sh competitions submissions -c enveda-CASMI26-molecule-id-mass-spectra --csv 2>/dev/null)
  row=$(printf '%s\n' "$rows" | awk -F, -v a="$AFTER" 'NR>1 && $1+0 > a+0' | grep -F -- "$DESC" | head -1)
  echo "$(date +%H:%M:%S) ${row:-(未提出 / 取得失敗)}"
  case "$row" in
    *COMPLETE*) ref=${row%%,*}; echo "$row" > "$OUTD/lb_${ref}.csv"; echo "LB $(echo "$row" | awk -F, '{print $(NF-1)}') ref $ref"; exit 0;;
    *ERROR*|*FAIL*) echo "$row" > "$OUTD/lb_error.csv"; echo "提出が ERROR"; exit 4;;
  esac
  [ $(( $(date +%s) - t0 )) -gt $(( 20 * 3600 )) ] && { echo "20h で LB が出ない"; exit 3; }
  sleep 900
done

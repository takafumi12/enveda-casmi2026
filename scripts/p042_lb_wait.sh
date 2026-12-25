#!/usr/bin/env bash
# PROP-042: ユーザーの提出 (説明文 "PROP-042 A+p4+q1q2 r1") を待って LB を取る (p033_lb_wait.sh の写し、出力先は p042-r1)。
#   nohup scripts/notify_run.sh p042-r1-lb data/processed/p042/logs/r1_lb.log -- bash scripts/p042_lb_wait.sh &
# 判定 (submission-p042-r1-rule: Δ1 = LB − 0.433) は記録してから手で当てる。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
DESC='PROP-042 A+p4+q1q2 r1'; AFTER=57055375      # 10-11 の最新の提出 (PROP-039 C1+D r1) より新しい ref
OUTD=experiments/evidence/p042-r1; mkdir -p "$OUTD"
t0=$(date +%s)
while true; do
  rows=$(scripts/kg.sh competitions submissions -c enveda-CASMI26-molecule-id-mass-spectra --csv 2>/dev/null)
  row=$(printf '%s\n' "$rows" | awk -F, -v a="$AFTER" 'NR>1 && $1+0 > a+0' | grep -F -- "$DESC" | head -1)
  echo "$(date +%H:%M:%S) ${row:-(未提出 / 取得失敗)}"
  case "$row" in
    *COMPLETE*) ref=${row%%,*}; echo "$row" > "$OUTD/lb_${ref}.csv"; echo "LB $(echo "$row" | awk -F, '{print $(NF-1)}') ref $ref"; exit 0;;
    *ERROR*|*FAIL*) echo "$row" > "$OUTD/lb_error.csv"; echo "提出が ERROR"; exit 4;;
  esac
  [ $(( $(date +%s) - t0 )) -gt $(( 48 * 3600 )) ] && { echo "48h で LB が出ない"; exit 3; }
  sleep 900
done

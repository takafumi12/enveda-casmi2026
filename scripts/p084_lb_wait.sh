#!/usr/bin/env bash
# PROP-084: ユーザーの提出 (説明文 "PROP-084 attack pubchemlite") を待って LB を取る (p071_lb_wait.sh の写し、出力先は p084-lb)。
# 判定 (submission-p084-rule、線 C: Δ1 = LB − 0.451 ≥ +0.002 で採用) は記録してから手で当てる。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
DESC='PROP-084 attack pubchemlite'; AFTER=57309448      # PROP-074 の提出 (LB 0.450、10-17) の ref
OUTD=experiments/evidence/p084-lb; mkdir -p "$OUTD"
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

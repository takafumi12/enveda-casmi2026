#!/usr/bin/env bash
# PROP-067: ユーザーの提出 (説明文 "PROP-067 attack glacier-ft") を待って LB を取る (p067_lb_wait.sh の写し、出力先は p067-lb)。
#   nohup scripts/notify_run.sh p067-lb data/processed/p067/logs/lb_wait.log -- bash scripts/p067_lb_wait.sh &
# 判定 (p067-prereg / submission-p067-rule、緩めた線: Δ1 = LB(土台 + FT) − LB(土台) > −0.003 で採用) は記録してから手で当てる。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
DESC='PROP-067 attack glacier-ft'; AFTER=57253837      # PROP-070 の提出より新しい ref
OUTD=experiments/evidence/p067-lb; mkdir -p "$OUTD"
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

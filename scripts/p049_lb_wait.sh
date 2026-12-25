#!/usr/bin/env bash
# PROP-049: ユーザーの提出 (説明文 "PROP-049 attack A-pos" / "PROP-049 cons A-pos") を待って LB を取る (p042_lb_wait.sh の写し)。
#   nohup scripts/notify_run.sh p049-<atk|cons>-lb data/processed/p049/logs/<atk|cons>_lb.log -- bash scripts/p049_lb_wait.sh <atk|cons> &
# 判定 (PROP-049 §3.1: Δ1 = LB − 基準、>= +0.003 採用 / <= −0.003 rejected / 間は tie で不採用) は記録してから手で当てる。
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
case "${1:-}" in
  atk)  DESC='PROP-049 attack A-pos'; BASE=0.438;;
  cons) DESC='PROP-049 cons A-pos';   BASE=0.376;;
  *) echo "usage: $0 atk|cons"; exit 2;;
esac
AFTER=57072027      # 10-11 の最新の提出 (PROP-035 2a C1+GL) より新しい ref
OUTD=experiments/evidence/p049-$1-lb; mkdir -p "$OUTD"
t0=$(date +%s)
while true; do
  rows=$(scripts/kg.sh competitions submissions -c enveda-CASMI26-molecule-id-mass-spectra --csv 2>/dev/null)
  row=$(printf '%s\n' "$rows" | awk -F, -v a="$AFTER" 'NR>1 && $1+0 > a+0' | grep -F -- "$DESC" | head -1)
  echo "$(date +%H:%M:%S) ${row:-(未提出 / 取得失敗)}"
  case "$row" in
    *COMPLETE*) ref=${row%%,*}; echo "$row" > "$OUTD/lb_${ref}.csv"; lb=$(echo "$row" | awk -F, '{print $(NF-1)}')
                echo "LB $lb ref $ref Δ1 = $(awk -v a="$lb" -v b="$BASE" 'BEGIN{printf "%+.3f", a-b}') (基準 $BASE)"; exit 0;;
    *ERROR*|*FAIL*) echo "$row" > "$OUTD/lb_error.csv"; echo "提出が ERROR"; exit 4;;
  esac
  [ $(( $(date +%s) - t0 )) -gt $(( 48 * 3600 )) ] && { echo "48h で LB が出ない"; exit 3; }
  sleep 900
done
